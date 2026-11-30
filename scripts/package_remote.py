"""Add remote-question detection to the shipped router artifact.

  python scripts/package_remote.py [--flag 0.10]   -> artifacts/router/novelty.npz, router.json gains "remote"

Detector: local_knn5 (the best of five on leave-one-dataset-out, reports/remote/detectors.md): how far a question is
from its 5 closest labelled training questions, relative to how far those questions are from their own neighbours.
Stores the bge-small embeddings of every labelled training question (float16), each one's own neighbour similarity,
and the threshold: the (1 - flag) quantile of validation scores (requirement: at most `flag` of familiar questions
are sent to the heavy model). The engine sends remote questions to the heavy model in balanced, accurate and deep
mode; fast mode keeps its latency promise. Evidence: reports/remote/results.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.splits import split_assign  # noqa: E402
from remote_detect import Detectors  # noqa: E402

ART = ROOT / "artifacts" / "router"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flag", type=float, default=0.10)
    ap.add_argument("--fallback", choices=["heavy", "topic", "topic_difficulty"], default="topic_difficulty")
    ap.add_argument("--heavy-weight", type=float, default=2.0,
                    help="topic fallbacks: the heavy model's predicted quality counts this many times")
    a_ = ap.parse_args()
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d1, _ = build_router_data(pool, arms, embedder=emb)   # every question the shipped router was trained on, judge-graded included
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    inner = split_assign(train.ids, train.use_case, seed=14, frac=(0.82, 0.18, 0.0))
    a, b = np.flatnonzero(inner == "train"), np.flatnonzero(inner == "val")
    vs = Detectors(train.emb[a], train.use_case[a]).scores(train.emb[b])["local_knn5"]
    t = float(np.quantile(vs, 1 - a_.flag))
    D = Detectors(train.emb, train.use_case)
    np.savez_compressed(ART / "novelty.npz", emb=train.emb.astype(np.float16), own=D.own.astype(np.float32))
    if a_.fallback == "topic_difficulty":
        import pickle

        from llm_router.eval.ratios import default_tau
        from llm_router.io_utils import read_jsonl
        from llm_router.routers.base import QualityRouter
        from llm_router.routers.difficulty import TopicDifficulty

        graders = {}
        for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
            graders.update({r["id"]: r["grader"] for r in read_jsonl(ROOT / "data" / p)})
        td = TopicDifficulty().fit(train, QualityRouter.load(ART / "basic.pkl"), default_tau([graders[i] for i in train.ids]))
        with open(ART / "difficulty.pkl", "wb") as fh:
            pickle.dump(td, fh)
        print("difficulty slope per model:", dict(zip(arms, np.round(td.b_, 3))))
    meta["remote"] = {"detector": "local_knn5", "threshold": t, "k": 5, "flag_familiar": a_.flag,
                      "heavy_arm": "qwen3-4b", "fallback": a_.fallback, "heavy_weight": a_.heavy_weight,
                      "modes": ["balanced", "accurate", "deep"] if a_.fallback == "heavy" else ["fast", "balanced", "accurate", "deep"], "n_reference": int(len(train)),
                      "source": "scripts/package_remote.py; evidence reports/remote/results.md, detectors.md"}
    (ART / "router.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["remote"], indent=1))


if __name__ == "__main__":
    main()
