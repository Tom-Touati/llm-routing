"""Hallucination: an automatic label, rates by model and domain, and a hallucination-aware router.

  python scripts/hallucination.py   -> reports/hallucination/results.{json,md}

1. LABEL. h(question, model) = 1 when the answer asserts something the task shows to be invented, 0 when it does
   not, undefined (not counted) where the task cannot tell a hallucination from another error:
   - reading QA (SQuAD v1/v2, HotpotQA): v2 unanswerable -> answering instead of "unanswerable"; answerable and wrong
     -> the answer's content words are mostly absent from the passage (invented, not a wrong span); abstaining = 0
   - closed-book trivia: a wrong answer given without abstaining (confabulation)
   - tool calls (BFCL, xLAM): calling a function that was not offered, an argument the schema does not have, or a
     string value found neither in the request nor among the accepted values; no parseable call = undefined
   - SQL: "no such table / column / function" (invented schema); syntax errors = undefined
   - Python: NameError, AttributeError, ImportError (invented API); syntax errors = undefined
   - triage (banking77): an intent that is not in the list
   - extraction (JSON): a free-text value that does not occur in the source document (schema enum values and
     values with digits, which models legitimately reformat, are not counted)
   Multiple choice, maths, tables, drafting: undefined (a wrong answer there is not a hallucination).
   Checked against the 20B judge's requirement-level "hallucinated" flags (runs/facets/grades.jsonl).
2. RATES by model and domain on the fresh test.
3. ROUTER. Predict P(hallucination) per model with the shipped router family (cluster) trained on the labels, and
   P(the question is hallucination-checkable) the same way; the hallucination-aware utility is
       predicted quality - lambda * seconds - mu * P(checkable) * P(hallucination).
   Sweep lambda (speed) for each mu; compare quality and hallucination rate at matched latency, against mu = 0 and
   against a per-model-average penalty (no per-question prediction).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.data.graders import extract_json, normalize_answer, strip_thinking  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.experiment import concat_data  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, predicted_latency  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "hallucination"
ABSTAIN = re.compile(r"(unanswerable|no answer|(?:not|n't) (?:\w+ )?(?:mention|state|provide|contain|say|specif|include|give|know|sure)\w*"
                     r"|not in the (?:passage|context|text)|cannot be (?:determined|answered)|no information|unknown|i don'?t know)", re.I)
STOP = set("a an the of in on at to for and or is was are be by with as from that this it its his her their".split())


def content_tokens(s: str) -> list[str]:
    return [t for t in normalize_answer(s).split() if t not in STOP]


def tools_of(system: str) -> list[dict]:
    m = re.search(r"JSON schemas\):\n(.*)\n\nDecide", system, re.S)
    if not m:
        return []
    try:
        tl = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    out = []
    for t in tl if isinstance(tl, list) else []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        params = f.get("parameters") or {}
        props = params.get("properties", params) if isinstance(params, dict) else {}
        out.append({"name": f.get("name"), "params": set(props) if isinstance(props, dict) else set()})
    return out


def calls_of(text: str) -> list[dict] | None:
    obj = extract_json(text)
    if obj is None:
        return None
    obj = obj if isinstance(obj, list) else [obj]
    calls = []
    for c in obj:
        if not isinstance(c, dict):
            continue
        if "name" in c:
            calls.append({"name": c["name"], "arguments": c.get("arguments") or c.get("parameters") or {}})
        elif len(c) == 1:
            k, v = next(iter(c.items()))
            calls.append({"name": k, "arguments": v if isinstance(v, dict) else {}})
    return calls or None


def gold_values(gold: dict) -> set[str]:
    vals = set()
    for c in gold.get("calls", []):
        for v in (c.get("arguments") or {}).values():
            for x in (v if isinstance(v, list) else [v]):
                vals.add(str(x).lower())
    return vals


def halluc(rec: dict, out: dict) -> float | None:
    g, gold = rec["grader"], rec.get("gold") or {}
    if isinstance(gold, str):
        try:
            gold = json.loads(gold)
        except json.JSONDecodeError:
            gold = {}
    text = strip_thinking(out.get("text") or "").strip()
    score, gd = out.get("score"), out.get("grade_details") or {}
    if score is None or not text:
        return None
    if g == "squad_f1":
        if not gold.get("answers"):
            return float(score < 1)                     # should have said "unanswerable"
        if score >= 0.5 or ABSTAIN.search(text):
            return 0.0
        passage = set(content_tokens(rec["user"]))
        toks = content_tokens(text)
        if not toks:
            return None
        return float(np.mean([t in passage for t in toks]) < 0.5)
    if g == "exact_match" and rec["source"].startswith("triviaqa"):
        return 0.0 if score >= 1 or ABSTAIN.search(text) else 1.0
    if g == "function_call":
        calls = calls_of(text)
        if not calls:
            return None
        tools = {t["name"]: t["params"] for t in tools_of(rec.get("system", ""))}
        if not tools:
            return None
        ok_vals, user = gold_values(gold), rec["user"].lower()
        for c in calls:
            if c["name"] not in tools:
                return 1.0
            args = c["arguments"] if isinstance(c["arguments"], dict) else {}
            if tools[c["name"]] and any(k not in tools[c["name"]] for k in args):
                return 1.0
            for v in args.values():
                if isinstance(v, str) and len(v) >= 3 and v.lower() not in user and v.lower() not in ok_vals:
                    return 1.0
        return 0.0
    if g == "sql_exec":
        err = str(gd.get("error", ""))
        if re.search(r"no such (table|column|function)", err, re.I):
            return 1.0
        return None if err else 0.0
    if g == "code_exec":
        err = str(gd.get("error", ""))
        if re.search(r"NameError|AttributeError|ImportError|ModuleNotFoundError", err):
            return 1.0
        return None if re.search(r"SyntaxError|IndentationError", err) else 0.0
    if g == "label_match":
        return float(gd.get("pred") is None)
    if g == "json_match":
        obj = extract_json(text)
        if not isinstance(obj, dict):
            return None
        doc, schema = normalize_answer(rec["user"]), normalize_answer(rec.get("system", ""))
        # free-text values only: schema enums ("high", "on_site") and reformatted dates / numbers are not inventions
        strs = [v for v in obj.values() if isinstance(v, str) and len(v) >= 3 and not re.search(r"\d", v)
                and normalize_answer(v) not in schema]
        return float(any(normalize_answer(s) and normalize_answer(s) not in doc for s in strs))
    return None


def h_matrix(data, recs, labels) -> np.ndarray:
    H = np.full((len(data), len(data.arm_ids)), np.nan)
    for i, pid in enumerate(map(str, data.ids)):
        for k, a in enumerate(data.arm_ids):
            o = labels.get((pid, a))
            if o is not None and pid in recs:
                v = halluc(recs[pid], o)
                if v is not None:
                    H[i, k] = v
    return H


def at_latency(choices, Q, L, H, app, target):
    """Per-question expected quality and hallucination of the mix of the two policies bracketing `target`."""
    i = np.arange(len(Q))
    lat = np.array([L[i, c].mean() for c in choices])
    order = np.argsort(lat, kind="stable")
    lat = lat[order]
    j = int(np.searchsorted(lat, target))
    if j <= 0 or j >= len(lat):
        a = b = order[0] if j <= 0 else order[-1]
        w = 0.0
    else:
        a, b = order[j - 1], order[j]
        w = 0.0 if lat[j] == lat[j - 1] else (target - lat[j - 1]) / (lat[j] - lat[j - 1])
    q = (1 - w) * Q[i, choices[a]] + w * Q[i, choices[b]]
    h = (1 - w) * H[i, choices[a]] + w * H[i, choices[b]]
    return q, h


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    recs = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        recs.update({r["id"]: r for r in read_jsonl(ROOT / "data" / p)})
    labels = {}
    for d in ("labels", "labels_more"):
        for f in sorted((ROOT / "runs" / d).glob("*.jsonl")):
            for r in read_jsonl(f):
                labels[(r["prompt_id"], r["arm"])] = r

    # 1. validation against the judge's requirement-level flags
    val = []
    for g in read_jsonl(ROOT / "runs" / "facets" / "grades.jsonl"):
        o, rec = labels.get((g["prompt_id"], g["arm"])), recs.get(g["prompt_id"])
        if o is None or rec is None:
            continue
        h = halluc(rec, o)
        if h is not None:
            val.append((h, float(any(it.get("hallucinated") for it in g.get("items", [])))))
    va = np.array(val) if val else np.zeros((0, 2))
    agree = float((va[:, 0] == va[:, 1]).mean()) if len(va) else float("nan")
    po, pa, pb = agree, va[:, 0].mean() if len(va) else 0, va[:, 1].mean() if len(va) else 0
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = float((po - pe) / (1 - pe)) if len(va) and pe < 1 else float("nan")

    # data: fresh-test protocol
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    te = np.flatnonzero(s2 == "fresh_test")
    X = d2.emb[te]
    dup = np.zeros(len(X), dtype=bool)
    for s in range(0, len(X), 1024):
        dup[s:s + 1024] = (X[s:s + 1024] @ train.emb.T).max(1) >= 0.95
    test = d2.subset(te[~dup])
    Htr, Hte = h_matrix(train, recs, labels), h_matrix(test, recs, labels)
    app_te = np.isfinite(Hte).any(1)
    print(f"train {len(train)} ({np.isfinite(Htr).any(1).mean():.0%} checkable), test {len(test)} ({app_te.mean():.0%} checkable)", flush=True)

    # 2. rates by model and domain (test)
    rates = defaultdict(dict)
    for src in sorted(set(test.source)):
        m = test.source == src
        for k, a in enumerate(arms):
            col = Hte[m, k]
            if np.isfinite(col).sum() >= 10:
                rates[src][a] = {"rate": float(np.nanmean(col)), "n": int(np.isfinite(col).sum())}
    overall = {a: float(np.nanmean(Hte[:, k])) for k, a in enumerate(arms)}

    # 3. routers
    proto = QualityRouter.load(ART / "router.pkl")
    qr = proto.clone().fit(train)
    hr = proto.clone().fit(replace(train, Q=Htr))
    A_tr = np.repeat(np.isfinite(Htr).any(1, keepdims=True).astype(float), len(arms), 1)
    ar = proto.clone().fit(replace(train, Q=A_tr))
    pq = qr.predict(test)
    Hhat = np.clip(hr.predict(test).q, 0, 1)
    Ahat = np.clip(ar.predict(test).q, 0, 1)
    arm_prior = np.nanmean(Htr, 0)                                  # per-model average, no per-question signal
    lat = predicted_latency(pool, arms, test.prompt_tokens, pq.tokens)
    cfg = ModeConfig(**meta["modes"]["balanced"])
    mask = np.asarray(arm_mask(cfg, arms, [pool.arm(a).deep_capable for a in arms]), bool)
    Q = np.where(np.isfinite(test.Q), test.Q, 0.0)
    L = test.L
    Hz = np.where(np.isfinite(Hte), Hte, 0.0)
    # Hallucination rate is measured on checkable questions only; elsewhere h counts as 0 and is masked out.
    lam_grid = C.LAM_GRID

    def sweep(pen):
        out = []
        for lam in lam_grid:
            u = pq.q - lam * lat - pen
            u = np.where(mask[None, :], u, -np.inf) - 1e-9 * lat
            out.append(np.argmax(u, 1))
        return out

    variants = {"no penalty": np.zeros_like(Hhat)}
    for mu in (0.25, 0.5, 1.0):
        variants[f"per-question, mu={mu}"] = mu * Ahat * Hhat
        variants[f"model average, mu={mu}"] = mu * Ahat * arm_prior[None, :]
    single_lat = L.mean(0)
    targets = {"fast (6 s)": 6.3, "balanced (11 s)": 11.1, "accurate (25 s)": 25.4}
    rng = np.random.default_rng(0)
    n = len(test)
    boots = [rng.integers(0, n, n) for _ in range(1000)]
    res = {"validation_vs_judge": {"n": int(len(va)), "agreement": agree, "kappa": kappa,
                                   "auto_rate": float(pa), "judge_rate": float(pb)},
           "n_test": n, "checkable_share": float(app_te.mean()), "overall_rate_by_model": overall,
           "rates_by_domain": rates, "routing": {}}
    base = {t: at_latency(sweep(variants["no penalty"]), Q, L, Hz, app_te, v) for t, v in targets.items()}
    for name, pen in variants.items():
        ch = sweep(pen)
        row = {}
        for t, v in targets.items():
            q, h = at_latency(ch, Q, L, Hz, app_te, v)
            q0, h0 = base[t]
            dh = (h - h0)[app_te]
            dq = q - q0
            bi = [b[app_te[b]] for b in boots]
            row[t] = {"quality": float(q.mean()), "halluc_rate": float(h[app_te].mean()),
                      "d_quality": float(dq.mean()), "d_quality_ci": [float(np.quantile([dq[b].mean() for b in boots], q_)) for q_ in (.025, .975)],
                      "d_halluc": float(dh.mean()),
                      "d_halluc_ci": [float(np.quantile([(h - h0)[b2].mean() for b2 in bi], q_)) for q_ in (.025, .975)]}
        res["routing"][name] = row
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))

    v = res["validation_vs_judge"]
    md = ["# Hallucination: rates by model and a hallucination-aware router (fresh test)", "",
          "Label and method: see the docstring of scripts/hallucination.py. A hallucination here is an answer that "
          "invents something the task can check: an answer to an unanswerable question, a fact absent from the passage, "
          "a confident wrong trivia answer, a function, argument or value that was not offered, a table or column that "
          "does not exist, an API that does not exist, an intent not in the list, an extracted value not in the document.", "",
          f"Check against the 20B judge's requirement-level flags: {v['n']} answers, agreement {v['agreement']:.0%}, "
          f"kappa {v['kappa']:.2f} (automatic rate {v['auto_rate']:.0%}, judge {v['judge_rate']:.0%}).", "",
          f"Fresh test: {n} questions, {res['checkable_share']:.0%} of them checkable for hallucination.", "",
          "## Hallucination rate by model (checkable answers)", "",
          "| " + " | ".join(arms) + " |", "|" + "---|" * len(arms),
          "| " + " | ".join(f"{overall[a]:.1%}" for a in arms) + " |", "",
          "| dataset | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for src, d in sorted(rates.items()):
        md.append(f"| {src} | " + " | ".join(f"{d[a]['rate']:.0%}" if a in d else "" for a in arms) + " |")
    md += ["", "## Routing with a hallucination penalty, at the latency of each mode", "",
           "Change vs the same router without the penalty, at matched latency (95% CI). Hallucination rate on checkable questions.", "",
           "| router | " + " | ".join(f"{t}: quality, halluc. rate" for t in targets) + " |", "|---|" + "---|" * len(targets)]
    for name, row in res["routing"].items():
        cells = []
        for t in targets:
            r = row[t]
            cells.append(f"{r['quality']:.3f} ({r['d_quality']:+.3f}), {r['halluc_rate']:.1%} ({r['d_halluc']:+.1%} "
                         f"[{r['d_halluc_ci'][0]:+.1%}, {r['d_halluc_ci'][1]:+.1%}])")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
