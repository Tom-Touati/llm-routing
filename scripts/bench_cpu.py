"""Measure CPU prefill and decode speed for each pool model and write artifacts/cpu_profile.json.

Run on the demo laptop during setup (so latency predictions match that machine), or on the
research box with the GPU hidden to emulate a laptop:
  CUDA_VISIBLE_DEVICES= taskset -c 0-7 python scripts/bench_cpu.py --threads 8

Backend: llama-cpp-python if importable, else a llama-server binary (--server-bin) with -ngl 0.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np


from llm_router.arms import load_pool

ROOT = Path(__file__).resolve().parents[1]

FILLER = ("The quarterly operations review covered supplier delays, the migration of the billing service, "
          "hiring for the support team, and a proposal to consolidate the analytics dashboards. ") * 40


def bench_llama_cpp(path: str, threads: int, n_prompt: int, n_gen: int) -> dict:
    from llama_cpp import Llama

    t0 = time.time()
    llm = Llama(model_path=path, n_ctx=4096, n_threads=threads, verbose=False)
    load_s = time.time() - t0
    toks = llm.tokenize(FILLER.encode())[:n_prompt]
    prompt = llm.detokenize(toks).decode("utf-8", "ignore")
    llm.create_completion(prompt[:200], max_tokens=4)  # warm-up
    llm.reset()
    t0 = time.time()
    llm.create_completion(prompt, max_tokens=1)
    prefill_s = time.time() - t0
    prefill_tps = len(toks) / prefill_s
    # fixed cost per call: time to the first token of a short prompt, minus its share of reading time
    short = "Summarise these meeting notes in two sentences for the team."
    ttft = []
    for _ in range(3):
        llm.reset()
        t0 = time.time()
        llm.create_completion(short, max_tokens=1)
        ttft.append(time.time() - t0)
    overhead_s = max(0.0, float(np.median(ttft)) - len(llm.tokenize(short.encode())) / prefill_tps)
    llm.reset()
    t0 = time.time()
    out = llm.create_completion("Write a long story about a lighthouse keeper.", max_tokens=n_gen, temperature=0.0)
    gen_s = time.time() - t0
    n_out = out["usage"]["completion_tokens"]
    return {"prefill_tps": prefill_tps, "decode_tps": n_out / gen_s, "load_s": load_s, "overhead_s": overhead_s}


def bench_server(bin_path: str, path: str, threads: int, n_prompt: int, n_gen: int, port: int = 8188) -> dict:
    import requests

    t0 = time.time()
    if bin_path.startswith("docker:"):  # e.g. docker:ghcr.io/ggml-org/llama.cpp:server-cuda, GPU hidden
        import os

        image = bin_path[len("docker:"):]
        subprocess.run(["docker", "rm", "-f", "llmr_bench"], capture_output=True)
        subprocess.run(["docker", "run", "-d", "--name", "llmr_bench", "--gpus", "all", "-e", "CUDA_VISIBLE_DEVICES=",
                        "-p", f"127.0.0.1:{port}:{port}", "-v", f"{os.path.realpath(path)}:/model.gguf:ro", image,
                        "-m", "/model.gguf", "--port", str(port), "--host", "0.0.0.0", "-ngl", "0", "-t", str(threads),
                        "-c", "4096", "--parallel", "1", "--cache-ram", "0"], check=True, capture_output=True)

        class _P:
            def terminate(self):
                subprocess.run(["docker", "rm", "-f", "llmr_bench"], capture_output=True)
        proc = _P()
    else:
        proc = subprocess.Popen([bin_path, "-m", path, "--port", str(port), "-ngl", "0", "-t", str(threads), "-c", "4096",
                                 "--parallel", "1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(300):
            try:
                if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        load_s = time.time() - t0
        r = requests.post(f"http://127.0.0.1:{port}/completion",
                          json={"prompt": FILLER[: n_prompt * 4], "n_predict": n_gen, "temperature": 0, "cache_prompt": False,
                                "ignore_eos": True}, timeout=600).json()
        t = r["timings"]
        return {"prefill_tps": t["prompt_per_second"], "decode_tps": t["predicted_per_second"], "load_s": load_s}
    finally:
        proc.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--n-prompt", type=int, default=512)
    ap.add_argument("--n-gen", type=int, default=96)
    ap.add_argument("--server-bin")
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "cpu_profile.json"))
    ap.add_argument("--ids", nargs="*", help="only these models")
    ap.add_argument("--merge", action="store_true", help="update --out in place, keeping other models")
    ap.add_argument("--calibrate", nargs="*", default=[], help="models re-measured only to compare with --out (not written)")
    a = ap.parse_args()
    pool = load_pool()
    res = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "threads": a.threads},
           "models": {}}
    if a.merge and Path(a.out).exists():
        res = json.loads(Path(a.out).read_text())
    for mid in (a.ids if a.ids is not None else list(pool.models)) + a.calibrate:
        path = str(Path(a.models_dir) / f"{mid}.gguf")
        if not Path(path).exists():
            print(f"skip {mid}: {path} missing")
            continue
        r = bench_server(a.server_bin, path, a.threads, a.n_prompt, a.n_gen) if a.server_bin else \
            bench_llama_cpp(path, a.threads, a.n_prompt, a.n_gen)
        r.setdefault("overhead_s", 0.05)
        if mid in a.calibrate:
            old = res["models"].get(mid, {})
            res.setdefault("calibration", {})[mid] = {"now": {k: round(v, 3) for k, v in r.items()}, "profile": old}
            print(f"calibration {mid}: decode now {r['decode_tps']:.1f} vs profile {old.get('decode_tps')}")
            continue
        res["models"][mid] = {k: round(v, 3) for k, v in r.items()}
        res["models"][mid]["measured"] = f"{platform.node()} {time.strftime('%Y-%m-%d')} threads={a.threads}"
        print(f"{mid:22s} prefill {r['prefill_tps']:7.1f} tok/s  decode {r['decode_tps']:6.1f} tok/s  "
              f"per-call {r['overhead_s']:.2f}s  load {r['load_s']:.1f}s")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
