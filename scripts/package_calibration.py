"""Ship a calibration set in the router artifact, so `llm-router bench` can refit the speed-dependent modes.

  python scripts/package_calibration.py   -> artifacts/router/calib.npz

The shipped router's predictions (predicted quality and answer length per model) and the real outcomes (graded
quality, real answer length) on the wave-2 TRAIN questions: labelled, never used to fit the shipped router (wave 1),
and not part of any test set. See src/llm_router/serve/recalibrate.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.arms import load_pool  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402

ART = ROOT / "artifacts" / "router"


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    x = d2.subset(np.flatnonzero(np.array([split[i] for i in d2.ids]) == "train"))
    pred = QualityRouter.load(ART / "router.pkl").predict(x)
    np.savez_compressed(ART / "calib.npz", arm_ids=np.array(arms), q_hat=pred.q.astype(np.float32),
                        tok_hat=pred.tokens.astype(np.float32), prompt_tokens=np.asarray(x.prompt_tokens, np.float32),
                        Q=x.Q.astype(np.float32), T=x.T.astype(np.float32))
    print(f"calibration set: {len(x)} questions -> {ART / 'calib.npz'}")


if __name__ == "__main__":
    main()
