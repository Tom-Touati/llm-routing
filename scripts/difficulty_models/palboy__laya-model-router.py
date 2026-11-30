"""palboy/laya-model-router (Apache-2.0): a Laya fine-tune that picks qwen3-0.6b / qwen3.5-4b / qwen3VL / cloud, with its
bundled question schema. Fields: p_small (qwen3-0.6b), p_4b, p_vl, p_cloud, route_tier (expected tier: 0.6b = 0,
4b = 1, cloud = 2; the vision route counts as 1). fp16 weights, batch 8 (2 for texts over 1,500 characters) to stay
near 1.2 GB of GPU memory; fp16 matches fp32 on the probes.

  TRANSFORMERS_NO_TF=1 .venv_bert/bin/python scripts/difficulty_models/palboy__laya-model-router.py
"""
import json

import laya
import torch
from huggingface_hub import snapshot_download

from common import questions, write

TIER = {"qwen3-0.6b": 0.0, "qwen3.5-4b": 1.0, "qwen3VL": 1.0, "cloud": 2.0}
FIELD = {"qwen3-0.6b": "p_small", "qwen3.5-4b": "p_4b", "qwen3VL": "p_vl", "cloud": "p_cloud"}


def predict(agent, states, schema):
    """predict_batch with small batches, smaller still for long texts; results in input order."""
    out = [None] * len(states)
    for batch, keep in ((8, lambda n: n <= 1500), (2, lambda n: n > 1500)):
        idx = [i for i, s in enumerate(states) if keep(len(json.dumps(s)))]
        for i, r in zip(idx, agent.predict_batch([states[i] for i in idx], schema, batch_size=batch)):
            out[i] = r
        torch.cuda.empty_cache()
    return out


def main():
    path = snapshot_download("palboy/laya-model-router")
    schema = json.load(open(f"{path}/questions.json", encoding="utf-8"))
    cuda = torch.cuda.is_available()
    agent = laya.load(path, device="cuda" if cuda else "cpu")
    if cuda:
        agent.model.half()
    qs = questions()
    out = predict(agent, [t for _, t in qs], schema)
    rows = []
    for (i, _), r in zip(qs, out):
        p = r["answers"]["what_model"]["probabilities"]
        rows.append({"id": i, **{FIELD[k]: float(v) for k, v in p.items() if k in FIELD},
                     "route_tier": float(sum(TIER[k] * v for k, v in p.items() if k in TIER))})
    write("palboy__laya-model-router", rows)
    if cuda:
        print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
