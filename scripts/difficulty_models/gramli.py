"""Gramli/complexity-scorer: a LoRA on Qwen3-8B that answers {"complexity": 0.00-1.00} (non-thinking, temperature 0).

Served by llama.cpp (scripts/difficulty_models/gramli_serve.sh: the Qwen3-8B Q4_K_M GGUF + the adapter converted with
convert_lora_to_gguf.py; the adapter's `unembed_tokens` LoRA renamed to `lm_head`), queried with the model card's
system prompt. Scores in priority order (probes, the fresh test, the OOD reserve, then the rest) and appends as it
goes, so a time limit leaves a usable file.

  python scripts/difficulty_models/gramli.py --url http://127.0.0.1:8097 [--minutes 40] [--workers 16]
  -> data/external/difficulty/Gramli__complexity-scorer.jsonl  {"id", "complexity"}
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from difficulty_models.common import OUT_DIR, ROOT, questions  # noqa: E402

NAME = "Gramli__complexity-scorer"
SYSTEM = """
You are a prompt complexity classifier.

Estimate how difficult the user's request is for a capable
general-purpose LLM to answer correctly.

Complexity scores:
0.00 - Trivial
0.25 - Easy
0.50 - Moderate
0.75 - Hard
1.00 - Very Hard

Judge reasoning difficulty, not prompt length.

Return JSON only:
{"complexity":0.50}
"""


def ordered() -> list[tuple[str, str]]:
    qs = dict(questions())
    split = json.loads((ROOT / "data" / "more_split.json").read_text())
    ood = {json.loads(l)["id"] for l in open(ROOT / "data" / "reserve" / "reserve_ood.jsonl", encoding="utf-8")}
    rank = lambda i: (0 if i.startswith("probe:") else 1 if split.get(i) == "fresh_test" else 2 if i in ood else 3)
    return sorted(qs.items(), key=lambda kv: (rank(kv[0]), len(kv[1])))


def score(url: str, text: str) -> float | None:
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text[:12000]}],
            "temperature": 0.0, "max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}}
    for _ in range(3):
        try:
            r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=120)
            out = r.json()["choices"][0]["message"]["content"]
            m = re.search(r'"complexity"\s*:\s*([0-9.]+)', out)
            return float(m.group(1)) if m else None
        except Exception:
            time.sleep(2)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8097")
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{NAME}.jsonl"
    done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
    todo = [(i, t) for i, t in ordered() if i not in done]
    deadline, t0, n = time.time() + 60 * a.minutes, time.time(), 0
    with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for s in range(0, len(todo), 256):
            if time.time() > deadline:
                print("time limit reached", flush=True)
                break
            chunk = todo[s:s + 256]
            for (i, _), v in zip(chunk, ex.map(lambda it: score(a.url, it[1]), chunk)):
                if v is not None:
                    f.write(json.dumps({"id": i, "complexity": v}) + "\n")
                    n += 1
            f.flush()
            print(f"{len(done) + s + len(chunk)}/{len(done) + len(todo)}  {n / max(1e-9, time.time() - t0):.1f}/s", flush=True)
    print(f"{NAME}: {n} new rows -> {path}")


if __name__ == "__main__":
    main()
