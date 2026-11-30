"""Share of calls to each model, per mode, as the shipped demo routes them (all gates on).

  python scripts/mode_mix.py [--per-source 20] [--conversations 400]   -> reports/mode_mix/results.{json,md}

Sets: real first-turn conversation messages (data/conversations/conversations.jsonl, OpenAssistant and others; routing
needs only the text), a fixed random sample per benchmark dataset (waves 1-3) and per never-used dataset, the
no-task and very-simple-request rounds when present. Each message goes through RouterEngine.route exactly as in the
demo, once per mode.
"""
from __future__ import annotations

import argparse
import functools
import json
import random
from collections import Counter, defaultdict

from llm_router.io_utils import read_jsonl, repo_path
from llm_router.serve.engine import RouterEngine

MODES = ["fast", "balanced", "accurate", "deep"]


def sample(rows, n, seed=0):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=20)
    ap.add_argument("--conversations", type=int, default=400)
    a = ap.parse_args()
    sets: dict[str, list[str]] = {}
    conv = repo_path("data", "conversations", "conversations.jsonl")
    if conv.exists():
        sets["real conversations (first turns)"] = [r["user"] for r in sample(read_jsonl(conv), a.conversations)]
    by_src = defaultdict(list)
    for name in ("benchmark.jsonl", "benchmark_more.jsonl"):
        p = repo_path("data", name)
        if p.exists():
            for r in read_jsonl(p):
                by_src[("benchmark", r.get("source", "?"))].append(r["user"])
    p = repo_path("data", "reserve", "reserve_ood.jsonl")
    if p.exists():
        for r in read_jsonl(p):
            by_src[("never-used", r.get("source", "?"))].append(r["user"])
    for extra, label in ((repo_path("data", "no_task", "messages_extra.jsonl"), "no-task messages (new)"),):
        if extra.exists():
            sets[label] = [r.get("user") or r.get("text") for r in read_jsonl(extra)]
    simple = repo_path("data", "simple", "requests.jsonl")
    if simple.exists():
        for level, label in (("simple", "very simple requests"), ("medium", "medium requests")):
            txt = [r["user"] for r in read_jsonl(simple) if r.get("level") == level]
            if txt:
                sets[label] = txt
    for (grp, src), texts in sorted(by_src.items()):
        sets[f"{grp}: {src}"] = sample(texts, a.per_source)

    eng = RouterEngine(repo_path("artifacts", "router"))
    eng.features = functools.lru_cache(maxsize=None)(eng.features)     # one embedding per message for all modes
    arms = list(eng.arm_ids)
    res = {}
    for name, texts in sets.items():
        texts = [t for t in texts if t]
        res[name] = {"n": len(texts)}
        for m in MODES:
            c = Counter(eng.route(t, m).arm for t in texts)
            res[name][m] = {a: c[a] / max(1, len(texts)) for a in arms}
        print(name, len(texts), {a: round(v, 2) for a, v in res[name]["balanced"].items()}, flush=True)

    out = repo_path("reports", "mode_mix")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    short = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "qwen2.5-coder-1.5b": "coder", "granite-4.2-3b": "granite"}
    L = ["# Share of calls to each model, per mode (shipped demo, all gates on)", "",
         "Each message routed by RouterEngine.route as in the demo. Real conversations: first turns from public "
         "conversation datasets (unlabelled; routing needs only the text). Benchmark and never-used datasets: a fixed "
         f"random sample of {a.per_source} per dataset.", ""]

    def pooled(names):
        tot = sum(res[n]["n"] for n in names)
        return {m: {x: sum(res[n][m][x] * res[n]["n"] for n in names) / max(1, tot) for x in arms} for m in MODES}, tot

    groups = {"real conversations": [n for n in res if n.startswith("real")],
              "benchmark datasets (sample)": [n for n in res if n.startswith("benchmark:")],
              "never-used datasets (sample)": [n for n in res if n.startswith("never-used:")],
              "no-task messages": [n for n in res if n.startswith("no-task")],
              "very simple requests": [n for n in res if n.startswith("very simple")],
              "medium requests": [n for n in res if n.startswith("medium")]}
    L += ["## Overview", "", "| set | n | mode | " + " | ".join(short.get(x, x) for x in arms) + " |",
          "|---|---|---|" + "---|" * len(arms)]
    for g, names in groups.items():
        if not names:
            continue
        p, tot = pooled(names)
        for m in MODES:
            L.append(f"| {g if m == 'fast' else ''} | {tot if m == 'fast' else ''} | {m} | " +
                     " | ".join(f"{p[m][x]:.0%}" for x in arms) + " |")
    L += ["", "## Balanced mode by dataset", "", "| dataset | n | " + " | ".join(short.get(x, x) for x in arms) + " |",
          "|---|---|" + "---|" * len(arms)]
    for n, r in res.items():
        L.append(f"| {n} | {r['n']} | " + " | ".join(f"{r['balanced'][x]:.0%}" for x in arms) + " |")
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
