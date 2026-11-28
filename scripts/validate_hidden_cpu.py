"""Check that the model's-eye embedding computed in-process on CPU (llama-cpp-python, as the demo
laptop will do) matches the GPU llama-server embeddings the router was trained on.

  CUDA_VISIBLE_DEVICES= python scripts/validate_hidden_cpu.py --n 60 --threads 4
Writes reports/representations/cpu_vs_gpu.json: cosine similarity (raw and after centring),
nearest-neighbour agreement, and CPU time per question.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.features import Embedder  # noqa: E402
from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.matrix import _emb_cache_path  # noqa: E402


def unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    z = np.load(_emb_cache_path("qwen3-0.6b-hidden", "server"))
    ids = z["ids"].tolist()
    G = unit(z["emb"].astype(np.float32))
    gpu = dict(zip(ids, G))
    center = G.mean(0)
    recs = list(read_jsonl(ROOT / "data" / "benchmark.jsonl"))
    rng = np.random.default_rng(0)
    sample = [recs[i] for i in rng.choice(len(recs), a.n, replace=False)]
    e = Embedder("qwen3-0.6b-hidden@qwen3-0.6b", "llamacpp", n_threads=a.threads)
    t0 = time.time()
    e.encode(["warm up"])
    load_s = time.time() - t0
    times, C = [], []
    for r in sample:
        t = time.time()
        C.append(e.encode([r["user"]])[0])
        times.append(time.time() - t)
    C = np.stack(C)
    Gs = np.stack([gpu[r["id"]] for r in sample])
    raw_cos = (C * Gs).sum(1)
    cen_cos = (unit(C - center) * unit(Gs - center)).sum(1)
    # nearest neighbour among all GPU embeddings (excluding itself): same neighbour from CPU vs GPU query?
    Gc = unit(G - center)
    idx = {k: i for i, k in enumerate(ids)}
    agree = []
    for c, r in zip(unit(C - center), sample):
        s_cpu, s_gpu = Gc @ c, Gc @ Gc[idx[r["id"]]]
        s_cpu[idx[r["id"]]] = s_gpu[idx[r["id"]]] = -9
        top_cpu, top_gpu = set(np.argsort(-s_cpu)[:32]), set(np.argsort(-s_gpu)[:32])
        agree.append(len(top_cpu & top_gpu) / 32)
    out = {"n": a.n, "threads": a.threads, "load_s": round(load_s, 2),
           "ms_per_question": {"median": round(1000 * float(np.median(times)), 1), "p90": round(1000 * float(np.quantile(times, 0.9)), 1),
                               "max": round(1000 * max(times), 1)},
           "cosine_raw": {"min": float(raw_cos.min()), "median": float(np.median(raw_cos))},
           "cosine_centred": {"min": float(cen_cos.min()), "median": float(np.median(cen_cos))},
           "top32_neighbour_overlap": {"min": float(min(agree)), "mean": float(np.mean(agree))}}
    dest = ROOT / "reports" / "representations"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "cpu_vs_gpu.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
