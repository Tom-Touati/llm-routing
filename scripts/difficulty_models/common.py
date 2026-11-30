"""Shared by every difficulty-model scorer: the questions to score and the output format.

Each scorer (scripts/difficulty_models/<name>.py) writes data/external/difficulty/<name>.jsonl, one line per question:
    {"id": ..., "<field>": float, ...}       numeric fields only (difficulty / complexity / P(hard) / tier index ...),
                                              oriented as the model defines them; the evaluation finds the direction.
Then: python scripts/difficulty_models_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "external" / "difficulty"
PROBES = ["create a list in python with the numbers 1 to 5", "write a python function that adds two numbers",
          "how do I reverse a string in python?",
          "write a python function that returns the n-th Fibonacci number using memoization",
          "write a function that finds the longest palindromic substring in O(n) time (Manacher's algorithm)",
          "i love toast", "What is the capital of Canada?",
          "Prove that the square root of 2 is irrational.",
          "A train leaves at 09:40 and arrives at 13:05. How long is the trip in minutes?"]


def questions() -> list[tuple[str, str]]:
    """(id, text): every first- and second-wave question, the OOD reserve, the reserve_in sample and the probes."""
    def rows(path, keep=None):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if keep is None or r["id"] in keep:
                yield r["id"], r["user"]
    sample = {l.strip() for l in open(ROOT / "data" / "reserve" / "reserve_in_sample_ids.txt") if l.strip()}
    wave2 = {l.strip() for l in open(ROOT / "data" / "more_ids_4000.txt") if l.strip()}
    out = dict(rows(ROOT / "data" / "benchmark.jsonl"))
    out.update(rows(ROOT / "data" / "benchmark_more.jsonl", wave2))
    out.update(rows(ROOT / "data" / "reserve" / "reserve_ood.jsonl"))
    out.update(rows(ROOT / "data" / "reserve" / "reserve_in.jsonl", sample))
    out.update({f"probe:{i}": p for i, p in enumerate(PROBES)})
    return sorted(out.items(), key=lambda kv: len(kv[1]))          # similar lengths per batch: less padding


def write(name: str, rows: list[dict]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{name}.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)} rows -> {p}")
    return p
