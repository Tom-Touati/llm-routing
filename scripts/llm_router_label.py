"""Label every question with an LLM-as-router's answers (exploratory; see reports/llm_router/).

For each question two chat requests go to a llama.cpp server running the router model, both with
max_tokens=1, temperature=0, top-20 logprobs and thinking off:
  pick       which of the five models (letters A-E) answers correctly fastest
  diff       difficulty for a 1-2B model, 1-5
The top-20 first-token logprobs are folded onto the letters / digits (tokens such as " A" and "a"
count as "A") and normalised; "pick_mass" / "diff_mass" is the probability the top-20 put on a
valid answer before normalising. Output: runs/llm_router/<router_model>.jsonl, one line per
question, appended as it goes (re-running skips ids already present).

  python scripts/llm_router_label.py --router-model qwen3-1.7b --serve      # start, label, stop
  python scripts/llm_router_label.py --router-model qwen3-4b --serve --ids-file runs/llm_router/needed_ids.txt
  python scripts/llm_router_label.py --router-model qwen3-1.7b --url http://127.0.0.1:8095
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.io_utils import read_jsonl  # noqa: E402
from llm_router.routers.llm_router import DIFF_SYSTEM, DIGITS, LETTERS, PICK_SYSTEM, diff_user, pick_user  # noqa: E402

PORT = 8095
IMAGE = "ghcr.io/ggml-org/llama.cpp:server-cuda"


def container_name(model: str) -> str:
    return f"llmrouter_{model}"


def serve(model: str, port: int) -> str:
    name = container_name(model)
    real = os.path.realpath(ROOT / "models" / f"{model}.gguf")
    if not os.path.exists(real):
        sys.exit(f"missing model file {real}")
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)  # only ever our own name
    nv = os.path.expanduser("~/.nv_cache")
    os.makedirs(nv, exist_ok=True)
    args = ["docker", "run", "-d", "--name", name, "--gpus", "all", "-p", f"127.0.0.1:{port}:{port}",
            "-v", f"{real}:/model.gguf:ro", "-v", f"{nv}:/root/.nv", "-e", "CUDA_CACHE_MAXSIZE=4294967296", IMAGE,
            "-m", "/model.gguf", "--port", str(port), "--host", "0.0.0.0", "--jinja", "-ngl", "99", "--parallel", "8",
            "-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0", "--flash-attn", "on", "--cache-ram", "1024"]
    subprocess.run(args, check=True, capture_output=True)
    url = f"http://127.0.0.1:{port}"
    for _ in range(240):
        try:
            if requests.get(f"{url}/health", timeout=3).ok:
                print(f"{name} ready on {port}", flush=True)
                return url
        except requests.RequestException:
            pass
        st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True).stdout.strip()
        if st != "true":
            print(subprocess.run(["docker", "logs", "--tail", "40", name], capture_output=True, text=True).stderr)
            sys.exit(f"{name} died")
        time.sleep(2)
    sys.exit(f"{name} not healthy after 480 s")


def stop(model: str):
    subprocess.run(["docker", "rm", "-f", container_name(model)], capture_output=True)
    print(f"stopped and removed {container_name(model)}", flush=True)


def fold(top: list[dict], keys: list[str]) -> tuple[dict, float]:
    """Sum the probability of every top token whose stripped, upper-cased text is a key."""
    acc = {k: 0.0 for k in keys}
    for t in top:
        tok = t.get("token", "").strip().upper().rstrip(".):")
        if tok in acc:
            acc[tok] += math.exp(t["logprob"])
    mass = sum(acc.values())
    if mass <= 0:
        return {k: 1.0 / len(keys) for k in keys}, 0.0
    return {k: v / mass for k, v in acc.items()}, mass


def ask(session: requests.Session, url: str, system: str, user: str, retries: int = 5) -> dict:
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
    for k in range(retries):
        try:
            r = session.post(f"{url}/v1/chat/completions", json=body, timeout=300)
            r.raise_for_status()
            j = r.json()
            ch = j["choices"][0]
            content = (ch.get("logprobs") or {}).get("content") or []
            top = content[0]["top_logprobs"] if content else []
            return {"top": top, "text": ch["message"].get("content", ""), "prompt_tokens": j["usage"]["prompt_tokens"]}
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))
            print(f"retry {k + 1}: {e}", flush=True)


def label_one(session, url, rec) -> dict:
    text = rec["user"]
    p = ask(session, url, PICK_SYSTEM, pick_user(text))
    d = ask(session, url, DIFF_SYSTEM, diff_user(text))
    pick, pm = fold(p["top"], LETTERS)
    diff, dm = fold(d["top"], DIGITS)
    return {"id": rec["id"], "pick": pick, "pick_mass": pm, "pick_text": p["text"], "pick_prompt_tokens": p["prompt_tokens"],
            "diff": diff, "diff_mass": dm, "diff_text": d["text"], "diff_prompt_tokens": d["prompt_tokens"]}


def questions(limit: int | None = None, ids_file: str | None = None) -> list[dict]:
    out = list(read_jsonl(ROOT / "data" / "benchmark.jsonl"))
    # wave 2 = the 4,000 ids of data/more_ids_4000.txt (more_split.json also holds wave-3 ids)
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    more_ids = {i for i in (ROOT / "data" / "more_ids_4000.txt").read_text().split() if i in split}
    out += [r for r in read_jsonl(ROOT / "data" / "benchmark_more.jsonl") if r["id"] in more_ids]
    seen, uniq = set(), []
    for r in out:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    if ids_file:  # e.g. only the prompts the fresh-test evaluation uses (auto-graded wave 1 + wave 2)
        want = set(Path(ids_file).read_text().split())
        uniq = [r for r in uniq if r["id"] in want]
    return uniq[:limit] if limit else uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router-model", required=True)
    ap.add_argument("--url")
    ap.add_argument("--serve", action="store_true", help="start our own container, label, then stop and remove it")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids-file", help="label only these ids (whitespace-separated)")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out or ROOT / "runs" / "llm_router" / f"{a.router_model}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)}
    todo = [r for r in questions(a.limit, a.ids_file) if r["id"] not in done]
    print(f"{a.router_model}: {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    url = serve(a.router_model, a.port) if a.serve else (a.url or f"http://127.0.0.1:{a.port}")
    lock, t0, n = threading.Lock(), time.time(), 0
    try:
        local = threading.local()

        def work(rec):
            if not hasattr(local, "s"):
                local.s = requests.Session()
            return label_one(local.s, url, rec)

        with ThreadPoolExecutor(a.workers) as ex, open(out, "a", encoding="utf-8") as f:
            futs = [ex.submit(work, r) for r in todo]
            for fu in as_completed(futs):
                row = fu.result()
                with lock:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    n += 1
                if n % 250 == 0:
                    el = time.time() - t0
                    print(f"{n}/{len(todo)} in {el:.0f}s ({n / el:.1f}/s)", flush=True)
        print(f"done: {n} in {time.time() - t0:.0f}s", flush=True)
    finally:
        if a.serve:
            stop(a.router_model)


if __name__ == "__main__":
    main()
