"""Precompute benchmark embeddings for several laptop-friendly embedders and time them.

  python scripts/embed_all.py --embedders BAAI/bge-small-en-v1.5 BAAI/bge-base-en-v1.5 ...
Writes data/cache/emb_<backend>_<name>.npz and reports/embedders_timing.json (ms per question,
single-question latency on this CPU, which is what the router pays at run time).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.features import Embedder  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import embed_cached  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedders", nargs="+", required=True)
    ap.add_argument("--backend", default="fastembed")
    ap.add_argument("--bench", nargs="+", default=[str(ROOT / "data" / "benchmark.jsonl")])
    a = ap.parse_args()
    recs = [r for b in a.bench for r in read_jsonl(b)]
    ids, texts = [r["id"] for r in recs], [r["user"] for r in recs]
    out_path = ROOT / "reports" / "embedders_timing.json"
    timing = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in a.embedders:
        t0 = time.time()
        embed_cached(ids, texts, name, a.backend)
        batch_s = time.time() - t0
        e = Embedder(name, a.backend)
        e.encode(["warm up"])
        samples = texts[:: max(1, len(texts) // 50)][:50]
        t1 = time.time()
        for t in samples:
            e.encode([t])
        single_ms = (time.time() - t1) / len(samples) * 1000
        dim = int(e.encode(["x"]).shape[1])
        timing[name] = {"backend": a.backend, "dim": dim, "single_question_ms": round(single_ms, 1),
                        "batch_total_s": round(batch_s, 1), "n": len(ids)}
        print(f"{name:45s} dim={dim:5d} single={single_ms:7.1f} ms  batch={batch_s:6.0f}s", flush=True)
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(timing, indent=1))


if __name__ == "__main__":
    main()
