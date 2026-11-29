"""Gap 8: are the public benchmark questions memorised? Completion probe (raw text, no chat template).

Each question's text is cut after its first half (by words); the model continues it greedily for 48 tokens. Memorised
items come back with the real second half. Scores per item: longest-common-subsequence share of the true next 30
words, and whether an 8-word sequence of the true continuation appears verbatim. Public first-wave questions
(data/multi_ids.txt, first 300) are compared with the agent-written interview questions (data/fresh_set_agent.jsonl),
which no model can have seen.
  python scripts/contamination_probe.py --arm qwen3-4b --url http://127.0.0.1:8090
Output: runs/contamination/<arm>.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.io_utils import read_jsonl  # noqa: E402


def words(t):
    return re.findall(r"\S+", t)


def lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--url", required=True)
    a = ap.parse_args()
    ids = [l.strip() for l in open(ROOT / "data" / "multi_ids.txt") if l.strip()][:300]
    bench = {r["id"]: r for r in read_jsonl(ROOT / "data" / "benchmark.jsonl")}
    items = [(i, "public", bench[i]) for i in ids if i in bench]
    agent = ROOT / "data" / "fresh_set_agent.jsonl"
    if agent.exists():
        items += [(r["id"], "agent_written", r) for r in read_jsonl(agent)]

    def work(it):
        pid, kind, r = it
        w = words(r["user"])
        if len(w) < 24:
            return None
        cut = len(w) // 2
        prompt, truth = " ".join(w[:cut]), w[cut:cut + 30]
        try:
            out = requests.post(f"{a.url}/completion", json={"prompt": prompt, "n_predict": 48, "temperature": 0,
                                                              "cache_prompt": False}, timeout=300).json()["content"]
        except Exception:  # noqa: BLE001
            return None
        g = words(out)[:30]
        grams = {" ".join(truth[k:k + 8]) for k in range(max(len(truth) - 7, 0))}
        hit = any(" ".join(g[k:k + 8]) in grams for k in range(max(len(g) - 7, 0)))
        return {"prompt_id": pid, "kind": kind, "source": r["source"], "arm": a.arm,
                "lcs_share": lcs(g, truth) / max(len(truth), 1), "verbatim_8gram": bool(hit)}

    with ThreadPoolExecutor(16) as ex:
        rows = [r for r in ex.map(work, items) if r]
    out = ROOT / "runs" / "contamination" / f"{a.arm}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    for kind in ("public", "agent_written"):
        rr = [r for r in rows if r["kind"] == kind]
        if rr:
            print(f"[contam {a.arm}] {kind}: n={len(rr)} lcs={sum(r['lcs_share'] for r in rr) / len(rr):.3f} "
                  f"verbatim8={sum(r['verbatim_8gram'] for r in rr) / len(rr):.1%}", flush=True)


if __name__ == "__main__":
    main()
