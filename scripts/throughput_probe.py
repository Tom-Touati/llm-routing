"""Measure aggregate generation throughput against a running llama-server at several concurrencies.

  python scripts/throughput_probe.py --url http://127.0.0.1:8090 --conc 8 16 32 --n 64 --max-tokens 256
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_router.backends import ServerBackend  # noqa: E402

TOPICS = ["supply chain risk", "quarterly hiring", "cloud cost review", "incident postmortem", "customer churn",
          "data retention policy", "release planning", "vendor negotiation"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--conc", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--no-logprobs", action="store_true")
    a = ap.parse_args()
    be = ServerBackend(a.url)
    be.generate([{"role": "user", "content": "warm up"}], max_tokens=8)
    for c in a.conc:
        msgs = [[{"role": "user", "content": f"Write a detailed memo about {TOPICS[i % len(TOPICS)]} (version {i})."}]
                for i in range(a.n)]
        t = time.time()
        with ThreadPoolExecutor(c) as ex:
            rs = list(ex.map(lambda m: be.generate(m, max_tokens=a.max_tokens, logprobs=not a.no_logprobs), msgs))
        dt = time.time() - t
        tok = sum(r.completion_tokens for r in rs)
        print(f"conc={c:3d}  {tok / dt:7.0f} tok/s  {a.n / dt:5.2f} req/s  mean_out={tok / a.n:.0f}", flush=True)


if __name__ == "__main__":
    main()
