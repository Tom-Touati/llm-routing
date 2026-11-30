"""TextCortex/raya (Apache-2.0): a Laya fine-tune for 3-tier routing, with the card's minimal routing question and its
512-token input budget. Fields: p_small, p_medium, p_frontier, raya_tier (expected tier, 0-2). fp16 weights, batch 8
(2 for texts over 1,500 characters) to stay near 1.2 GB of GPU memory.

  TRANSFORMERS_NO_TF=1 .venv_bert/bin/python scripts/difficulty_models/TextCortex__raya.py
"""
import json

import laya
import torch

from common import questions, write

ROUTE = {"type": "choice", "instructions": "Route this prompt to a model.",
         "criteria": {"small_model": "simple requests", "medium_model": "moderately complex requests",
                      "frontier_model": "very hard requests"}}
TIER = {"small_model": 0.0, "medium_model": 1.0, "frontier_model": 2.0}


def predict(agent, states, schema):
    """predict_batch with small batches, smaller still for long texts; results in input order."""
    out = [None] * len(states)
    for batch, keep in ((8, lambda n: n <= 1500), (2, lambda n: n > 1500)):
        idx = [i for i, s in enumerate(states) if keep(len(json.dumps(s)))]
        for i, r in zip(idx, agent.predict_batch([states[i] for i in idx], schema, batch_size=batch, max_len=512)):
            out[i] = r
        torch.cuda.empty_cache()
    return out


def main():
    cuda = torch.cuda.is_available()
    agent = laya.Agent("TextCortex/raya", device="cuda" if cuda else "cpu")
    if cuda:
        agent.model.half()
    qs = questions()
    out = predict(agent, [{"prompt": t} for _, t in qs], {"route": ROUTE})
    rows = []
    for (i, _), r in zip(qs, out):
        p = r["answers"]["route"]["probabilities"]
        rows.append({"id": i, "p_small": float(p["small_model"]), "p_medium": float(p["medium_model"]),
                     "p_frontier": float(p["frontier_model"]), "raya_tier": float(sum(TIER[k] * v for k, v in p.items()))})
    write("TextCortex__raya", rows)
    if cuda:
        print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
