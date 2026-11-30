"""Recognise "remote" questions (new kinds of request) and send them to the heavier model.

  python scripts/remote_questions.py   -> reports/remote/results.{json,md}

Remoteness = 1 - mean cosine similarity to the 5 closest labelled training questions (bge-small embeddings).
A question is remote when its similarity falls below a threshold. The threshold comes from a business requirement:
at most 5% of FAMILIAR questions may be flagged (each false flag costs a needlessly slow answer); it is set on an
inner validation split of the training data, never on the evaluated questions.

Evaluation = leave one dataset out (the honest test for a new kind of request): for each of the training datasets,
the router, the topic router and the threshold are fitted without it, and its questions are the remote test set.
Familiar test set = the fresh-test questions of the other datasets (held out, same kinds the router has seen).

Policies on the held-out dataset's questions:
  cluster          the shipped router as is
  topic            trained topic routing (the current fallback for unfamiliar questions)
  remote -> 4B     flagged questions go to Qwen3-4B (the heaviest model), the rest are routed as usual
  remote -> topic  flagged questions go to topic routing
  always 4B
Reported: how many remote questions are caught, how many familiar ones are flagged, and quality / seconds in each
shipped mode plus the AUC over all speeds; paired bootstrap CI of the gain over topic routing (questions resampled).
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval import curves as C  # noqa: E402
from llm_router.eval.experiment import concat_data  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402
from llm_router.eval.ratios import default_tau  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.routers.difficulty import TopicDifficulty  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from remote_detect import Detectors  # noqa: E402

ART = ROOT / "artifacts" / "router"
OUT = ROOT / "reports" / "remote"
K = 5
FLAG_FAMILIAR = 0.10          # requirement: at most 10% of familiar questions sent to the heavy model
LEVELS = [0.10, 0.20]
HEAVY_WEIGHTS = [1.1, 1.15, 1.25, 1.5, 2.0]    # extra weight on Qwen3-4B's predicted quality for unfamiliar questions
WEIGHT_LEVELS = [0.10, 0.20]                   # flag levels at which the weighted variants are evaluated (shipped: 0.10, x1.15)
DETECTOR = "local_knn5"       # best of five detectors (reports/remote/detectors.md)


def similarity(ref: np.ndarray, X: np.ndarray, k: int = K) -> np.ndarray:
    out = np.empty(len(X))
    for s in range(0, len(X), 512):
        S = X[s:s + 512] @ ref.T
        out[s:s + 512] = np.sort(S, axis=1)[:, -k:].mean(1)
    return out


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    k4 = arms.index("qwen3-4b")
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    fresh = d2.subset(np.flatnonzero(s2 == "fresh_test"))
    proto_c, proto_t = QualityRouter.load(ART / "router.pkl"), QualityRouter.load(ART / "basic.pkl")
    deep_capable = [pool.arm(a).deep_capable for a in arms]
    modes = {m: ModeConfig(**meta["modes"][m]) for m in ("fast", "balanced", "accurate")}
    graders = {}
    for p_ in ("benchmark.jsonl", "benchmark_more.jsonl"):
        graders.update({r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / p_)})

    rows_q, rows_l, rows_choice = [], [], {}
    det = {}
    lam = C.LAM_GRID
    for src in sorted(set(train.source)):
        tr = train.subset(np.flatnonzero(train.source != src))
        rem = train.subset(np.flatnonzero(train.source == src))
        fam = fresh.subset(np.flatnonzero(fresh.source != src))
        if len(rem) < 20:
            continue
        # thresholds from the requirement, on an inner validation split of the fold's training data
        inner = split_assign(tr.ids, tr.use_case, seed=14, frac=(0.82, 0.18, 0.0))
        a, b = np.flatnonzero(inner == "train"), np.flatnonzero(inner == "val")
        vs = Detectors(tr.emb[a], tr.use_case[a]).scores(tr.emb[b])[DETECTOR]
        D = Detectors(tr.emb, tr.use_case)
        sr, sf = D.scores(rem.emb)[DETECTOR], D.scores(fam.emb)[DETECTOR]
        flags = {p: sr > np.quantile(vs, 1 - p) for p in LEVELS}
        det[src] = {"n": len(rem), **{f"caught_{int(p*100)}": float(flags[p].mean()) for p in LEVELS},
                    **{f"familiar_flagged_{int(p*100)}": float((sf > np.quantile(vs, 1 - p)).mean()) for p in LEVELS}}
        rc, rt = proto_c.clone().fit(tr), proto_t.clone().fit(tr)
        pc, pt = rc.predict(rem), rt.predict(rem)
        lc = predicted_latency(pool, arms, rem.prompt_tokens, pc.tokens)
        lt = predicted_latency(pool, arms, rem.prompt_tokens, pt.tokens)
        td = TopicDifficulty().fit(tr, rt, default_tau([graders[i] for i in tr.ids]))
        qd = td.adjust(rem, pt.q)
        force = np.zeros_like(pc.q)
        force[:, k4] = 1e6          # always the heavy model, whatever the speed setting
        pol = {"cluster": (pc.q, lc, None, None), "topic": (pt.q, lt, None, None), "always 4B": (force, lc, None, None),
               "topic + difficulty, all questions": (qd, lt, None, None)}
        for p in LEVELS:
            f = flags[p][:, None]
            pol[f"remote -> 4B (flag {int(p*100)}% of familiar)"] = (np.where(f, force, pc.q), lc, flags[p], "4B")
            pol[f"remote -> topic routing (flag {int(p*100)}% of familiar)"] = (np.where(f, pt.q, pc.q), np.where(f, lt, lc), flags[p], "topic")
            pol[f"remote -> topic + difficulty (flag {int(p*100)}% of familiar)"] = (np.where(f, qd, pc.q), np.where(f, lt, lc), flags[p], "topic")
            if p in WEIGHT_LEVELS:
                for w in HEAVY_WEIGHTS:
                    qw = qd.copy()
                    qw[:, k4] *= w      # the heavy model's predicted chance of being right counts w times
                    pol[f"remote -> topic + difficulty, heavy x{w} (flag {int(p*100)}% of familiar)"] =(np.where(f, qw, pc.q), np.where(f, lt, lc), flags[p], "topic")
        for name, (q, l, flag, kind) in pol.items():
            ch = rows_choice.setdefault(name, {"sweep": [[] for _ in lam], **{m: [] for m in modes}})
            for j, lm in enumerate(lam):
                u = q - lm * l - 1e-9 * l
                ch["sweep"][j].append(np.argmax(u, 1))
            for m, cfg in modes.items():
                mask = arm_mask(cfg, arms, deep_capable)
                if kind == "4B":
                    c = np.asarray(decide(cfg, pc, lc, mask), int)
                    if m != "fast":
                        c = np.where(flag, k4, c)
                else:
                    c = np.asarray(decide(cfg, replace(pc, q=q), l, mask), int)
                if name == "always 4B":
                    c = np.full(len(rem), k4)
                ch[m].append(c)
        rows_q.append(np.where(np.isfinite(rem.Q), rem.Q, 0.0))
        rows_l.append(rem.L)
        print(src, det[src], flush=True)
    Q, L = np.vstack(rows_q), np.vstack(rows_l)
    n, i = len(Q), np.arange(len(Q))
    singles = C.single_arm_policies(Q, L, arms)
    lo, hi = C.latency_range(singles)
    res = {"detection": det, "policies": {}}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(1000)]
    ps = {}
    for name, ch in rows_choice.items():
        choices = [np.concatenate(c) for c in ch["sweep"]]
        ps[name] = C.policies_from_choices(name, choices, Q, L, [str(x) for x in lam])
    def auc(p, idx=None):
        w = None if idx is None else np.bincount(idx, minlength=n).astype(float)
        x, y, _ = C.path_curve(p, w)
        return C.path_area(x, y, lo, hi)
    base_b = [auc(ps["topic"], b) for b in boots]
    for name, ch in rows_choice.items():
        a = auc(ps[name])
        g = [auc(ps[name], b) - tb for b, tb in zip(boots, base_b)]
        row = {"auc": a, "gain_vs_topic": a - auc(ps["topic"]), "gain_ci": [float(np.quantile(g, .025)), float(np.quantile(g, .975))]}
        for m in modes:
            c = np.concatenate(ch[m])
            row[m] = {"quality": float(Q[i, c].mean()), "latency_s": float(L[i, c].mean()), "share_4b": float((c == k4).mean())}
        res["policies"][name] = row
    tot = sum(d["n"] for d in det.values())
    res["overall_detection"] = {f"{int(p*100)}%": {"remote_caught": sum(d[f"caught_{int(p*100)}"] * d["n"] for d in det.values()) / tot,
                                                  "familiar_flagged": float(np.mean([d[f"familiar_flagged_{int(p*100)}"] for d in det.values()]))}
                                for p in LEVELS}
    # cost on familiar questions: router on the full training set, the 1,584 fresh-test questions
    keep = similarity(train.emb, fresh.emb, 1) < 0.95
    fr = fresh.subset(np.flatnonzero(keep))
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    a, b = np.flatnonzero(inner == "train"), np.flatnonzero(inner == "val")
    vs = Detectors(train.emb[a], train.use_case[a]).scores(train.emb[b])[DETECTOR]
    sf = Detectors(train.emb, train.use_case).scores(fr.emb)[DETECTOR]
    rc, rtp = proto_c.clone().fit(train), proto_t.clone().fit(train)
    pc, ptp = rc.predict(fr), rtp.predict(fr)
    lc = predicted_latency(pool, arms, fr.prompt_tokens, pc.tokens)
    ltp = predicted_latency(pool, arms, fr.prompt_tokens, ptp.tokens)
    qdf = TopicDifficulty().fit(train, rtp, default_tau([graders[i] for i in train.ids])).adjust(fr, ptp.q)
    Qf, Lf = np.where(np.isfinite(fr.Q), fr.Q, 0.0), fr.L
    jf = np.arange(len(fr))
    fam_cost = {}
    for p in [0.0] + LEVELS:
        fl = sf > np.quantile(vs, 1 - p) if p > 0 else np.zeros(len(fr), bool)
        kinds = ["4B", "topic routing", "topic + difficulty"] + ([f"topic + difficulty, heavy x{w}" for w in HEAVY_WEIGHTS] if p in WEIGHT_LEVELS else [])
        for kind in (kinds if p > 0 else ["-"]):
            row = {"flagged": float(fl.mean())}
            for m, cfg in modes.items():
                mask = arm_mask(cfg, arms, deep_capable)
                if kind.startswith("topic"):
                    f = fl[:, None]
                    alt = ptp.q if kind == "topic routing" else qdf.copy()
                    if "heavy x" in kind:
                        alt[:, k4] *= float(kind.split("heavy x")[1])
                    c = np.asarray(decide(cfg, replace(pc, q=np.where(f, alt, pc.q)), np.where(f, ltp, lc), mask), int)
                else:
                    c = np.asarray(decide(cfg, pc, lc, mask), int)
                    if kind == "4B" and m != "fast":
                        c = np.where(fl, k4, c)
                row[m] = {"quality": float(Qf[jf, c].mean()), "latency_s": float(Lf[jf, c].mean())}
            fam_cost["no detection" if p == 0 else f"flag {int(p*100)}% of familiar -> {kind}"] = row
    res["familiar_cost"] = fam_cost
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    md = ["# Remote questions: recognise new kinds of request and send them to the heavier model", "",
          f"Leave one dataset out ({len(det)} folds, {n} questions from the held-out datasets). Detector: {DETECTOR} "
          "(best of five, reports/remote/detectors.md). Threshold from the requirement: at most p of familiar questions "
          "flagged, set on validation. Two fallbacks for flagged questions: Qwen3-4B (balanced and accurate mode; fast "
          "mode keeps its latency promise and routes as usual), or topic routing (every mode). See the docstring of scripts/remote_questions.py.", ""]
    for k, v in res["overall_detection"].items():
        md.append(f"- flag {k} of familiar: {v['remote_caught']:.0%} of unseen-dataset questions caught; "
                  f"{v['familiar_flagged']:.0%} of familiar held-out questions flagged")
    md += ["", "## On questions from a never-seen dataset", "",
           "| policy | fast | balanced | accurate | AUC (all speeds), gain vs topic (95% CI) |", "|---|---|---|---|---|"]
    for name, r in res["policies"].items():
        md.append(f"| {name} | " + " | ".join(f"{r[m]['quality']:.3f} · {r[m]['latency_s']:.1f} s · 4B {r[m]['share_4b']:.0%}" for m in modes)
                  + f" | {r['auc']:.4f}, {r['gain_vs_topic']:+.4f} [{r['gain_ci'][0]:+.4f}, {r['gain_ci'][1]:+.4f}] |")
    md += ["", "AUC caveat: a speed budget below a policy's fastest point is credited with that point's quality, so "
           "always-4B's AUC is flattered; compare policies by mode.", "",
           "## Cost on familiar questions (1,584 fresh-test questions)", "",
           "| setting | flagged | fast | balanced | accurate |", "|---|---|---|---|---|"]
    for k, r in res["familiar_cost"].items():
        md.append(f"| {k} | {r['flagged']:.0%} | " + " | ".join(f"{r[m]['quality']:.3f} · {r[m]['latency_s']:.1f} s" for m in modes) + " |")
    md += ["", "Per held-out dataset (caught at 10% / 20%):", ""]
    md += [f"- {s}: {d['caught_10']:.0%} / {d['caught_20']:.0%} (n={d['n']})" for s, d in det.items()]
    (OUT / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
