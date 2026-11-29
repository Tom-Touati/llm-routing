"""Add the hallucination-risk predictors to the shipped router artifact.

  python scripts/package_halluc.py   -> artifacts/router/{halluc.pkl,checkable.pkl}, router.json gains halluc_penalty

Same family and settings as the shipped router (cluster), trained on every labelled training question (wave 1 +
wave-2 train; the fresh test stays held out) with the automatic hallucination label of scripts/hallucination.py:
  halluc.pkl     P(hallucination | question, model), on questions where the label is defined
  checkable.pkl  P(the question is one where a hallucination can be checked)
The engine multiplies the two (risk); in balanced mode it subtracts weight x risk from predicted quality (fresh test:
+0.017 quality, -0.9 hallucination points, +1.1 s), and in every mode it warns when the chosen model's risk is in
the top 10% seen in training (declining those answers would avoid about 40% of hallucinations: reports/hallucination/shipped.md).
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from hallucination import h_matrix  # noqa: E402
from llm_router.arms import load_pool  # noqa: E402
from llm_router.eval.experiment import concat_data  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import build_router_data  # noqa: E402
from llm_router.routers.base import QualityRouter  # noqa: E402

ART = ROOT / "artifacts" / "router"
PENALTY = {"balanced": 1.0}   # fast mode is a hard latency budget: the penalty changed nothing there (shipped.md)
WARN_SHARE = 0.10              # warn on the riskiest 10% of answers (threshold set on training questions)


def main():
    meta = json.loads((ART / "router.json").read_text())
    arms = meta["arm_ids"]
    pool = load_pool(arm_ids=arms)
    e = meta.get("embedder") or pool.embedder
    emb = (e["name"], e["backend"]) if isinstance(e, dict) else tuple(e)
    d1, _ = build_router_data(pool, arms, quality_source="auto_only", embedder=emb)
    d2, _ = build_router_data(pool, arms, bench=str(ROOT / "data" / "benchmark_more.jsonl"),
                              label_dir=str(ROOT / "runs" / "labels_more"), quality_source="auto_only", embedder=emb)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    s2 = np.array([split[i] for i in d2.ids])
    train = concat_data(d1, d2.subset(np.flatnonzero(s2 == "train")))
    recs = {}
    for p in ("benchmark.jsonl", "benchmark_more.jsonl"):
        recs.update({r["id"]: r for r in read_jsonl(ROOT / "data" / p)})
    labels = {}
    for d in ("labels", "labels_more"):
        for f in sorted((ROOT / "runs" / d).glob("*.jsonl")):
            for r in read_jsonl(f):
                if r["arm"] in arms:
                    labels[(r["prompt_id"], r["arm"])] = r
    H = h_matrix(train, recs, labels)
    A = np.repeat(np.isfinite(H).any(1, keepdims=True).astype(float), len(arms), 1)
    proto = QualityRouter.load(ART / "router.pkl")
    hr = proto.clone().fit(replace(train, Q=H))
    ar = proto.clone().fit(replace(train, Q=A))
    hr.save(ART / "halluc.pkl")
    ar.save(ART / "checkable.pkl")
    from llm_router.policy import ModeConfig, arm_mask, decide, predicted_latency

    pred = proto.predict(train)
    lat = predicted_latency(pool, arms, train.prompt_tokens, pred.tokens)
    risk = np.clip(hr.predict(train).q, 0, 1) * np.clip(ar.predict(train).q, 0, 1)
    cfg = ModeConfig(**meta["modes"]["balanced"])
    mask = arm_mask(cfg, arms, [pool.arm(a).deep_capable for a in arms])
    c = np.asarray(decide(cfg, replace(pred, q=pred.q - PENALTY["balanced"] * risk), lat, mask), int)
    meta["halluc_warn"] = float(np.quantile(risk[np.arange(len(train)), c], 1 - WARN_SHARE))
    meta["halluc_penalty"] = PENALTY
    meta["halluc_model"] = {"n_train": int(len(train)), "n_checkable": int(np.isfinite(H).any(1).sum()),
                            "rate_by_model": {a: float(np.nanmean(H[:, k])) for k, a in enumerate(arms)},
                            "source": "scripts/package_halluc.py; label: scripts/hallucination.py"}
    (ART / "router.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["halluc_model"], indent=1))


if __name__ == "__main__":
    main()
