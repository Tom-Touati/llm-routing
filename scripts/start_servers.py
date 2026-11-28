"""Start one CPU llama-server per pool model and write artifacts/server_urls.json.

Fallback demo backend for when the llama.cpp bundled in llama-cpp-python is too old for a model
architecture. Download a prebuilt llama.cpp release for your OS (github.com/ggml-org/llama.cpp/releases)
and point --bin at llama-server. Ctrl+C stops all servers.

  python scripts/start_servers.py --bin C:\\tools\\llama\\llama-server.exe --threads 8
  llm-router run samples/sample_inputs.txt --backend server --server-urls artifacts/server_urls.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.arms import load_pool  # noqa: E402


def main():
    import requests

    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--base-port", type=int, default=8101)
    ap.add_argument("--ctx", type=int, default=8192)
    a = ap.parse_args()
    meta = json.loads((ROOT / "artifacts" / "router" / "router.json").read_text())
    pool = load_pool(arm_ids=meta["arm_ids"])
    procs, urls = [], {}
    for i, mid in enumerate(pool.models):
        port = a.base_port + i
        path = ROOT / "models" / f"{mid}.gguf"
        procs.append(subprocess.Popen([a.bin, "-m", str(path), "--port", str(port), "--host", "127.0.0.1", "-ngl", "0",
                                       "-t", str(a.threads), "-c", str(a.ctx), "--parallel", "1", "--jinja"],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        urls[mid] = f"http://127.0.0.1:{port}"
    for mid, url in urls.items():
        for _ in range(240):
            try:
                if requests.get(url + "/health", timeout=1).status_code == 200:
                    print(f"ready {mid} at {url}")
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            print(f"WARNING: {mid} not ready at {url}")
    out = ROOT / "artifacts" / "server_urls.json"
    out.write_text(json.dumps(urls, indent=1))
    print(f"wrote {out}; Ctrl+C to stop")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
