"""Few-shot inputs for the fresh test (exploratory, prereg_answer_space.md).

For each second-wave `fresh_test` prompt, the up to 3 most similar TRAINING questions (first wave + second-wave
`train`; bge-small cosine >= --min-sim, near-copies >= 0.95 excluded as in the fresh test) are attached with their
reference answers written in the task's reply format. Writes data/fewshot_fresh.jsonl (benchmark records + "shots"
+ "shot_sims") and data/fewshot_fresh_ids.txt. The router decides at run time whether to use them (top-1 >= theta).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.answer_space import load_golden, shot_answer  # noqa: E402
from llm_router.io_utils import read_jsonl, write_jsonl  # noqa: E402
from llm_router.matrix import embed_cached  # noqa: E402

EMB = ("BAAI/bge-small-en-v1.5", "fastembed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sim", type=float, default=0.75)
    ap.add_argument("--dup", type=float, default=0.95)
    ap.add_argument("--max-user-chars", type=int, default=2500)
    a = ap.parse_args()
    golden = load_golden()
    main_ids = {l.strip() for l in open(ROOT / "data" / "main_ids.txt") if l.strip()}
    more_ids = [l.strip() for l in open(ROOT / "data" / "more_ids_4000.txt") if l.strip()]
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    split = split.get("split", split)
    first = [r for r in read_jsonl(ROOT / "data" / "benchmark.jsonl") if r["id"] in main_ids]
    more = {r["id"]: r for r in read_jsonl(ROOT / "data" / "benchmark_more.jsonl")}
    second = [more[i] for i in more_ids if i in more]
    pool = [r for r in first + [r for r in second if split.get(r["id"]) == "train"]]
    pool = [(r, shot_answer(r, golden)) for r in pool]
    pool = [(r, s) for r, s in pool if s]
    test = [r for r in second if split.get(r["id"]) == "fresh_test" and r.get("grader") != "judge_reference"]
    Ep = embed_cached([r["id"] for r, _ in pool], [r["user"] for r, _ in pool], *EMB)
    Et = embed_cached([r["id"] for r in test], [r["user"] for r in test], *EMB)
    S = Et @ Ep.T
    S[S >= a.dup] = -1.0                      # near-copies are not examples (same rule as the fresh test)
    out, n_with = [], 0
    for i, r in enumerate(test):
        top = np.argsort(-S[i])[:3]
        top = [j for j in top if S[i, j] >= a.min_sim]
        if not top:
            continue
        n_with += 1
        shots = [{"user": pool[j][0]["user"][: a.max_user_chars], "answer": pool[j][1][:1500], "id": pool[j][0]["id"]}
                 for j in top]
        out.append({**r, "shots": shots, "shot_sims": [float(S[i, j]) for j in top]})
    write_jsonl(ROOT / "data" / "fewshot_fresh.jsonl", out)
    (ROOT / "data" / "fewshot_fresh_ids.txt").write_text("\n".join(r["id"] for r in out) + "\n")
    top1 = np.array([r["shot_sims"][0] for r in out])
    print(f"{len(test)} fresh-test prompts; {n_with} have >=1 training example with sim >= {a.min_sim}; "
          f"top-1 >= 0.8: {(top1 >= 0.8).sum()}, >= 0.85: {(top1 >= 0.85).sum()}, >= 0.9: {(top1 >= 0.9).sum()}")


if __name__ == "__main__":
    main()
