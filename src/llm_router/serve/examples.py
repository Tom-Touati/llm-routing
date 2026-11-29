"""Solved training questions shipped with the router, for few-shot prompting.

artifacts/router/examples.npz    ids, emb (float16, bge-small, unit norm)
artifacts/router/examples.jsonl  {id, user, answer} with the answer written in the task's reply format

At answer time the router may add the up-to-3 most similar examples (cosine >= theta, near-copies >= 0.95
skipped) as earlier turns of the conversation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ExampleStore:
    def __init__(self, ids, emb, rows):
        self.ids, self.emb, self.rows = list(ids), np.asarray(emb, dtype=np.float32), rows

    @classmethod
    def build(cls, recs: list[dict], answers: list[str], emb: np.ndarray, max_user: int = 1500, max_answer: int = 1000):
        rows = [{"id": r["id"], "user": r["user"][:max_user], "answer": a[:max_answer]} for r, a in zip(recs, answers)]
        return cls([r["id"] for r in recs], emb, rows)

    def save(self, d: str | Path):
        d = Path(d)
        np.savez_compressed(d / "examples.npz", ids=np.asarray(self.ids), emb=self.emb.astype(np.float16))
        with open(d / "examples.jsonl", "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, d: str | Path):
        d = Path(d)
        z = np.load(d / "examples.npz", allow_pickle=False)
        rows = [json.loads(l) for l in open(d / "examples.jsonl", encoding="utf-8") if l.strip()]
        return cls(z["ids"].tolist(), z["emb"], rows)

    def retrieve(self, q_emb: np.ndarray, theta: float, k: int = 3, dup: float = 0.95) -> list[dict]:
        s = self.emb @ np.asarray(q_emb, dtype=np.float32)
        s[s >= dup] = -1.0
        top = np.argsort(-s)[:k]
        if not len(top) or s[top[0]] < theta:
            return []
        return [{**self.rows[j], "sim": float(s[j])} for j in top if s[j] >= theta]
