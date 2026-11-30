"""convaiinnovations/laya (Apache-2.0), zero-shot, with laya's own preset routing question "difficulty" (score over
trivial / easy / moderate / hard). Fields: laya_difficulty (expected level, 0-3), p_trivial, p_easy, p_moderate, p_hard.

  TRANSFORMERS_NO_TF=1 .venv_bert/bin/python scripts/difficulty_models/convaiinnovations__laya.py
"""
import laya
import torch

from common import questions, write

Q = {"difficulty": laya.router_questions()["difficulty"]}
LEVELS = ("p_trivial", "p_easy", "p_moderate", "p_hard")


def main():
    agent = laya.Agent("convaiinnovations/laya", device="cuda" if torch.cuda.is_available() else "cpu", vegaml=False)
    qs = questions()
    out = agent.predict_batch([{"request": t} for _, t in qs], Q, batch_size=32)          # questions() is already sorted by length
    rows = []
    for (i, _), r in zip(qs, out):
        a = r["answers"]["difficulty"]
        rows.append({"id": i, "laya_difficulty": float(a["score"]),
                     **{k: float(a["probabilities"][str(j)]) for j, k in enumerate(LEVELS)}})
    write("convaiinnovations__laya", rows)


if __name__ == "__main__":
    main()
