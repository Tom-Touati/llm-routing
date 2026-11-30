"""Self-consistency as a difficulty signal: do the smallest model's repeated answers agree when it is right?

  python scripts/self_consistency.py   -> reports/self_consistency/results.md

Uses the multi-sample labels (runs/labels_multi/: 600 first-wave questions, every model answered 4 more times at
temperature 0.7) and the greedy labels (runs/labels/). Agreement = share of the 4 samples whose answer matches the
greedy answer (normalised text for short answers; token-set Jaccard >= 0.6 for long ones). Compared with the mean token
log-probability: AUROC for "the greedy answer is right", and correlation with the share of the five models solving.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from llm_router.corpus import ARMS
from llm_router.data.graders import normalize_answer, strip_thinking
from llm_router.eval.ratios import default_tau
from llm_router.io_utils import read_jsonl, repo_path

SHORT = {"exact_match", "mc_letter", "label_match", "numeric_match", "squad_f1"}


def text(r):
    return normalize_answer(strip_thinking(r.get("text") or ""))


def agree(a: str, b: str, short: bool) -> float:
    if short:
        return float(a == b)
    A, B = set(a.split()), set(b.split())
    return float(len(A & B) / max(1, len(A | B)) >= 0.6)


def main():
    bench = {r["id"]: r for r in read_jsonl(repo_path("data", "benchmark.jsonl"))}
    greedy = {(r["prompt_id"], r["arm"]): r for a in ARMS for r in read_jsonl(repo_path("runs", "labels", f"{a}.jsonl"))}
    multi = defaultdict(list)
    for a in ARMS:
        for r in read_jsonl(repo_path("runs", "labels_multi", f"{a}.jsonl")):
            multi[(r["prompt_id"], a)].append(r)
    ids = sorted({pid for pid, a in multi if a == "qwen3-0.6b" and pid in bench})
    tau = dict(zip(ids, default_tau([bench[i]["grader"] for i in ids])))
    L = ["# Self-consistency vs log-probability as a difficulty signal", "",
         f"{len(ids)} first-wave questions with 4 extra samples at temperature 0.7 per model.", "",
         "| model | right (greedy) | AUROC agreement | AUROC log-prob | corr(agreement, share of models solving) | corr(log-prob, share solving) |",
         "|---|---|---|---|---|---|"]
    res = {}
    solved = {}
    for i in ids:
        ok = [greedy.get((i, a), {}).get("score") for a in ARMS]
        ok = [s >= tau[i] - 1e-9 for s in ok if s is not None]
        solved[i] = np.mean(ok) if ok else np.nan
    for a in ARMS:
        rows = []
        for i in ids:
            g, ms = greedy.get((i, a)), multi.get((i, a), [])
            if g is None or g.get("score") is None or len(ms) < 2:
                continue
            short = bench[i]["grader"] in SHORT
            ag = np.mean([agree(text(g), text(m), short) for m in ms])
            rows.append((g["score"] >= tau[i] - 1e-9, ag, g.get("mean_logprob", np.nan), solved[i]))
        y, ag, lp, sv = (np.array(c, float) for c in zip(*rows))
        okl, oks = np.isfinite(lp), np.isfinite(sv)
        has_lp = okl.sum() > 10 and len(set(y[okl])) == 2
        r = {"n": len(y), "right": float(y.mean()), "auroc_agreement": float(roc_auc_score(y, ag)),
             "auroc_logprob": float(roc_auc_score(y[okl], lp[okl])) if has_lp else float("nan"),
             "corr_agreement_solved": float(np.corrcoef(ag[oks], sv[oks])[0, 1]),
             "corr_logprob_solved": float(np.corrcoef(lp[oks & okl], sv[oks & okl])[0, 1]) if has_lp else float("nan")}
        res[a] = r
        L.append(f"| {a} | {r['right']:.0%} | {r['auroc_agreement']:.3f} | {r['auroc_logprob']:.3f} | "
                 f"{r['corr_agreement_solved']:+.2f} | {r['corr_logprob_solved']:+.2f} |")
    out = repo_path("reports", "self_consistency")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
