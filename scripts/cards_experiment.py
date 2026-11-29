"""Question-card experiment (dev stage only; rival = trained topic routing).

A card (runs/facets/decomp.jsonl, row["card"] + row["requirements"]) is written offline by
gpt-oss-20b for every labelled question: topics, knowledge fields, answer type, a blind
expected-answer sketch, when it is useful, likely pitfalls, difficulty, language, requirements.

Representation = concatenation of unit-norm blocks, then L2-normalised:
  [question embedding] + one block per card text field (embedded on its own) + one structured
  block (answer-type one-hot, difficulty, language, requirement-type indicators, #requirements).
Blocks make field dropout and ablations cheap: a "missing" field is a zero block.

Conditions
  a  question only                      (baseline)
  b  oracle card                        (question + full card for every split; upper bound: the
                                         laptop cannot run the 20B model at routing time)
  b_drop  oracle card, router trained with field dropout (p=0.3), evaluated on full cards
  c  distilled card                     (ridge: question embedding -> card representation, fitted on
                                         train with 5-fold cross-fitting; routers see only predictions)
  c_drop  router trained on oracle cards with field dropout, evaluated on distilled cards
  e_minus_<field>  oracle card without one field group (which fields carry the signal)

Topic routers always classify from the question embedding (RouterData.emb_q), so the rival is
identical in every condition.

  python scripts/cards_experiment.py [--quality-source auto_only] [--B 200] [--skip-ablation]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import default_specs, run_comparison  # noqa: E402
from llm_router.features import Embedder  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.routers.skills import SKILL_TYPES  # noqa: E402
from llm_router.splits import near_duplicates, split_assign  # noqa: E402

try:
    from llm_router.facets import ANSWER_TYPES
except Exception:
    ANSWER_TYPES = []

MAIN_ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
TEXT_FIELDS = ["requirements", "topics", "knowledge_fields", "expected_answer", "useful_when", "likely_pitfalls"]
GROUPS = TEXT_FIELDS + ["structured"]
FAMILIES = ["no_routing", "topic_trained", "topic_gold", "knn", "logreg_emb"]


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def field_text(row: dict, field: str) -> str:
    if field == "requirements":
        return "; ".join(f"{r.get('type')}: {r.get('text')}" for r in row.get("requirements") or []) or "none"
    v = (row.get("card") or {}).get(field)
    if isinstance(v, list):
        v = ", ".join(map(str, v))
    return str(v) if v not in (None, "") else "none"


def embed_fields(ids, rows, name, backend):
    """Per-field embeddings with an on-disk cache keyed by (embedder, field, prompt id, text hash)."""
    cache = ROOT / "data" / "cache" / f"cards_{name.replace('/', '__').split('@')[0]}.npz"
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        have = dict(zip(z["keys"].tolist(), z["emb"]))
    keys, texts = {}, {}
    for f in TEXT_FIELDS:
        for i in ids:
            if i not in rows:
                continue
            t = field_text(rows[i], f)
            k = f"{f}|{i}|{hashlib.sha1(t.encode()).hexdigest()[:10]}"
            keys[(f, i)] = k
            if k not in have:
                texts[k] = t
    if texts:
        print(f"embedding {len(texts)} card field texts…", flush=True)
        ks = list(texts)
        E = Embedder(name, backend).encode([texts[k] for k in ks])
        for k, v in zip(ks, E):
            have[k] = v
        allk = list(have)
        np.savez(cache, keys=np.asarray(allk), emb=np.stack([have[k] for k in allk]))
    dim = len(next(iter(have.values()))) if have else 384
    zero = np.zeros(dim, dtype=np.float32)
    return {f: np.stack([have[keys[(f, i)]] if (f, i) in keys else zero for i in ids]) for f in TEXT_FIELDS}


def structured(ids, rows):
    out, has = [], []
    for i in ids:
        has.append(i in rows)
        r = rows.get(i, {})
        c = r.get("card") or {}
        at = [float(c.get("answer_type") == a) for a in ANSWER_TYPES]
        try:
            diff = (float(c.get("difficulty")) - 1) / 4
        except (TypeError, ValueError):
            diff = 0.5
        lang = [float(str(c.get("language", "en")).lower().startswith("en"))]
        types = {q.get("type") for q in r.get("requirements") or []}
        req = [float(t in types) for t in SKILL_TYPES]
        nreq = [min(len(r.get("requirements") or []), 5) / 5]
        out.append(at + [diff] + lang + req + nreq)
    S = np.asarray(out, dtype=np.float32)
    h = np.asarray(has)
    S = (S - S[h].mean(0)) / (S[h].std(0) + 1e-6)
    S[~h] = 0.0  # no card: structured block missing (zero), like field dropout
    return S


def build_rep(q, fields, S, groups, drop_mask=None):
    """drop_mask: (n, len(GROUPS)) bool, True = field missing for that row."""
    blocks = [unit(q)]
    for gi, g in enumerate(GROUPS):
        if g not in groups:
            continue
        B = unit(S) if g == "structured" else unit(fields[g])
        if drop_mask is not None:
            B = B * (~drop_mask[:, gi])[:, None]
        blocks.append(B)
    return unit(np.hstack(blocks)).astype(np.float32)


def distill(q_tr, Y_tr, q_other, folds=5, alpha=10.0, seed=0):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    oof = np.zeros_like(Y_tr)
    for a, b in KFold(folds, shuffle=True, random_state=seed).split(q_tr):
        oof[b] = Ridge(alpha=alpha).fit(q_tr[a], Y_tr[a]).predict(q_tr[b])
    full = Ridge(alpha=alpha).fit(q_tr, Y_tr)
    pred = lambda x: unit(full.predict(x)).astype(np.float32) if len(x) else np.zeros((0, Y_tr.shape[1]), np.float32)
    return unit(oof).astype(np.float32), [pred(x) for x in q_other]


def summarise(res):
    m = res["main"] if "main" in res else res
    sel = m["selected_learned"]
    out = {"selected": sel, "rival_auc": m["summary"]["topic_trained"]["auc"],
           "topic_gold_vs_rival": m["summary"].get("topic_gold", {}).get("gain_vs_rival")}
    for f, v in m["summary"].items():
        if f not in ("knn", "logreg_emb", "mlp"):
            continue
        out[f] = {"auc": v["auc"], "gain_vs_rival": v["gain_vs_rival"], "ci": v["gain_vs_rival_ci"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", nargs=2, default=["BAAI/bge-small-en-v1.5", "fastembed"])
    ap.add_argument("--quality-source", default="auto_only")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--ablation", action="store_true", help="also run the per-field ablation (slow)")
    ap.add_argument("--embed-only", action="store_true", help="only embed card fields of the rows present (pre-warm cache)")
    ap.add_argument("--families", nargs="*", default=FAMILIES)
    ap.add_argument("--decomp", default=str(ROOT / "runs" / "facets" / "decomp.jsonl"))
    ap.add_argument("--coverage", choices=["all", "carded"], default="all",
                    help="all: every labelled prompt, no card = all card fields missing; carded: only prompts with a card")
    a = ap.parse_args()
    t0 = time.time()
    rows = {}
    for r in read_jsonl(a.decomp):  # latest row per prompt wins (re-runs / judge swaps)
        if r.get("card"):
            rows[r["prompt_id"]] = r
    if a.embed_only:
        ids = sorted(rows)
        embed_fields(ids, rows, *a.embedder)
        print(f"cached card-field embeddings for {len(ids)} prompts")
        return
    pool = load_pool(arm_ids=MAIN_ARMS)
    pool.embedder = {"name": a.embedder[0], "backend": a.embedder[1]}
    data, _ = build_router_data(pool, MAIN_ARMS, quality_source=a.quality_source, embedder=tuple(a.embedder))
    has_card = np.array([i in rows for i in data.ids])
    print(f"{has_card.sum()}/{len(data)} labelled prompts have a card; coverage mode = {a.coverage}", flush=True)
    # Same dev protocol as run_experiments --stage dev and repr_experiment: seed 13 on ALL labelled
    # prompts, inner split of train, eval = outer val. The split is computed before any restriction.
    split = split_assign(data.ids, [f"{u}|{s}" for u, s in zip(data.use_case, data.source)], seed=13)
    nd = ~near_duplicates(data.emb, split, 0.95)
    tr_all = np.flatnonzero((split == "train") & nd)
    inner = split_assign(data.ids[tr_all], data.use_case[tr_all], seed=14, frac=(0.82, 0.18, 0.0))
    I = {"tr": tr_all[inner == "train"], "va": tr_all[inner == "val"], "te": np.flatnonzero((split == "val") & nd)}
    if a.coverage == "carded":  # coverage-restricted: same split, only prompts that have a card
        I = {k: v[has_card[v]] for k, v in I.items()}
    ids = list(data.ids)
    fields = embed_fields(ids, rows, *a.embedder)
    S = structured(ids, rows)
    missing = np.repeat(~has_card[:, None], len(GROUPS), axis=1)  # no card = every card field missing
    q = data.emb
    specs = [s for s in default_specs(None, fast=True) if s.family in set(a.families) | {"no_routing", "topic_trained"}]

    def run(name, rep_tr, rep_va, rep_te):
        tr = replace(data.subset(I["tr"]), emb=rep_tr, emb_q=q[I["tr"]])
        va = replace(data.subset(I["va"]), emb=rep_va, emb_q=q[I["va"]])
        te = replace(data.subset(I["te"]), emb=rep_te, emb_q=q[I["te"]])
        r = run_comparison(tr, va, te, pool, specs, B=a.B, seed=0, ensemble=False)
        s = summarise(r)
        print(f"[{name}] selected={s['selected']} " + " ".join(
            f"{f}={s[f]['gain_vs_rival']:+.4f}" for f in ("knn", "logreg_emb", "mlp") if f in s), flush=True)
        return s

    out = {"n": {k: int(len(v)) for k, v in I.items()}, "embedder": a.embedder, "quality_source": a.quality_source,
           "dropout": a.dropout, "coverage": a.coverage,
           "card_coverage": {k: float(has_card[v].mean()) for k, v in I.items()}, "conditions": {}}
    full = build_rep(q, fields, S, GROUPS, drop_mask=missing)
    out["conditions"]["a_question_only"] = run("a", q[I["tr"]], q[I["va"]], q[I["te"]])
    out["conditions"]["b_oracle_card"] = run("b", full[I["tr"]], full[I["va"]], full[I["te"]])
    rng = np.random.default_rng(0)
    drop = (rng.random((len(data), len(GROUPS))) < a.dropout) | missing
    full_drop = build_rep(q, fields, S, GROUPS, drop_mask=drop)
    out["conditions"]["b_drop_train"] = run("b_drop", full_drop[I["tr"]], full[I["va"]], full[I["te"]])
    trc, trn = I["tr"][has_card[I["tr"]]], I["tr"][~has_card[I["tr"]]]
    oof_c, (dtrn, dva, dte) = distill(q[trc], full[trc], [q[trn], q[I["va"]], q[I["te"]]])
    oof = np.zeros((len(I["tr"]), full.shape[1]), dtype=np.float32)
    pos = {j: k for k, j in enumerate(I["tr"])}
    oof[[pos[j] for j in trc]] = oof_c
    if len(trn):
        oof[[pos[j] for j in trn]] = dtrn
    out["conditions"]["c_distilled_card"] = run("c", oof, dva, dte)
    out["conditions"]["c_drop_train"] = run("c_drop", full_drop[I["tr"]], dva, dte)
    if a.ablation:
        for g in GROUPS:
            rep = build_rep(q, fields, S, [x for x in GROUPS if x != g], drop_mask=missing)
            out["conditions"][f"e_minus_{g}"] = run(f"-{g}", rep[I["tr"]], rep[I["va"]], rep[I["te"]])
    out["elapsed_s"] = time.time() - t0
    dest = ROOT / "reports" / ("cards" if a.coverage == "all" else "cards_carded")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "results.json").write_text(json.dumps(out, indent=1, default=float))
    L = ["# Question-card experiment (dev; rival = trained topic routing)", "",
         f"Prompts: train {out['n']['tr']}, val {out['n']['va']}, eval {out['n']['te']}; embedder {a.embedder[0]}; "
         f"quality {a.quality_source}; coverage {a.coverage} (card coverage "
         + ", ".join(f"{k} {v:.0%}" for k, v in out["card_coverage"].items()) + ").", "",
         "| condition | selected (val) | kNN vs rival | logistic vs rival | MLP vs rival |", "|---|---|---|---|---|"]
    for c, s in out["conditions"].items():
        cell = lambda f: f"{s[f]['gain_vs_rival']:+.4f} [{s[f]['ci'][0]:+.3f}, {s[f]['ci'][1]:+.3f}]" if f in s else ""
        L.append(f"| {c} | {s['selected']} | {cell('knn')} | {cell('logreg_emb')} | {cell('mlp')} |")
    (dest / "results.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {dest / 'results.md'} in {out['elapsed_s']:.0f}s")


if __name__ == "__main__":
    main()
