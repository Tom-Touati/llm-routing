"""Qwen3-0.6B's internal activations for every question (prefill only, no generation), for the hidden-state probe.

  python scripts/difficulty_models/qwen06_hidden.py [--variant label|serve] [--cpu-timing]
      -> data/external/difficulty/hidden/qwen3-0.6b[_serve].npz

variant "label": the prompt exactly as the labelling rendered it (the record's system prompt, any few-shot turns, the
user message; Qwen3 chat template with enable_thinking=False). variant "serve": what the demo would see (the demo's
generic system prompt + the user message), to check the probe survives the change of system prompt.

Saved per question, float16: the hidden state at the last prompt token (the generation point: "<think>\n\n</think>\n\n"
already appended) and the mean over the user turn and generation prompt (the system prompt is left out: under causal
attention its states do not depend on the question), at layers LAYERS (hidden_states index; 28 = after the final norm,
what llama.cpp's embedding endpoint returns).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROBES  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
LAYERS = [6, 11, 16, 20, 24, 28]
MAX_TOKENS = 4096
BATCH_TOKENS = 16000
SERVE_SYSTEM = ("You are a helpful assistant for employees of a large company. Answer accurately and concisely: give the "
                "answer first, then only the explanation that is needed. For code, give the code with at most two sentences "
                "of explanation.")      # = src/llm_router/serve/runner.py SYSTEM


def records() -> dict[str, dict]:
    """Every question the difficulty harness scores (waves 1-2, OOD reserve, reserve sample, probes) plus wave 3."""
    def rows(path, keep=None):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if keep is None or r["id"] in keep:
                yield r["id"], r
    ids = lambda p: {l.strip() for l in open(p) if l.strip()}
    out = dict(rows(ROOT / "data" / "benchmark.jsonl"))
    more = ids(ROOT / "data" / "more_ids_4000.txt")
    w3 = ROOT / "data" / "wave3_ids.txt"
    if w3.exists():
        more |= ids(w3)
    out.update(rows(ROOT / "data" / "benchmark_more.jsonl", more))
    out.update(rows(ROOT / "data" / "reserve" / "reserve_ood.jsonl"))
    out.update(rows(ROOT / "data" / "reserve" / "reserve_in.jsonl", ids(ROOT / "data" / "reserve" / "reserve_in_sample_ids.txt")))
    out.update({f"probe:{i}": {"id": f"probe:{i}", "user": p} for i, p in enumerate(PROBES)})
    return out


def messages(rec: dict, variant: str) -> list[dict]:
    if variant == "serve":
        return [{"role": "system", "content": SERVE_SYSTEM}, {"role": "user", "content": rec["user"]}]
    msgs = [{"role": "system", "content": rec["system"]}] if rec.get("system") else \
        [{"role": "system", "content": SERVE_SYSTEM}] if rec["id"].startswith("probe:") else []
    for shot in rec.get("shots") or []:        # same as labelling/run_generation.py messages_for
        msgs += [{"role": "user", "content": shot["user"]}, {"role": "assistant", "content": shot["answer"]}]
    return msgs + [{"role": "user", "content": rec["user"]}]


def encode(tok, msgs) -> tuple[list[int], int]:
    """Token ids of the full prompt and the index where the last user turn starts."""
    render = lambda m, gen: tok.apply_chat_template(m, tokenize=False, add_generation_prompt=gen, enable_thinking=False)
    full = tok(render(msgs, True), add_special_tokens=False)["input_ids"]
    start = len(tok(render(msgs[:-1], False), add_special_tokens=False)["input_ids"]) if len(msgs) > 1 else 0
    if len(full) > MAX_TOKENS:                 # keep the start (system prompt) and the end (question + generation point)
        full = full[: MAX_TOKENS // 4] + full[-(MAX_TOKENS - MAX_TOKENS // 4):]
        start = min(start, MAX_TOKENS // 4)
    return full, start


@torch.no_grad()
def states(model, batch: list[tuple[list[int], int]], device) -> dict[str, np.ndarray]:
    n, T = len(batch), max(len(t) for t, _ in batch)
    ids = torch.zeros((n, T), dtype=torch.long)
    att = torch.zeros((n, T), dtype=torch.long)
    for i, (t, _) in enumerate(batch):             # right padding: causal attention never sees the pads
        ids[i, : len(t)] = torch.tensor(t)
        att[i, : len(t)] = 1
    out = model(input_ids=ids.to(device), attention_mask=att.to(device), output_hidden_states=True)
    res = {}
    lens = torch.tensor([len(t) for t, _ in batch], device=device)
    starts = torch.tensor([s for _, s in batch], device=device)
    pos = torch.arange(T, device=device)[None, :]
    span = ((pos >= starts[:, None]) & (pos < lens[:, None])).float()
    for L in LAYERS:
        h = out.hidden_states[L].float()
        res[f"last_{L}"] = h[torch.arange(n, device=device), lens - 1].half().cpu().numpy()
        res[f"mean_{L}"] = ((h * span[:, :, None]).sum(1) / span.sum(1, keepdim=True)).half().cpu().numpy()
    return res


def cpu_timing(tok, recs, variant, n=50, threads=8) -> dict:
    torch.set_num_threads(threads)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float32).eval()
    rng = np.random.default_rng(0)
    keys = [k for k in recs if not k.startswith("probe:")]
    pick = [keys[i] for i in rng.choice(len(keys), n, replace=False)]
    times, toks = [], []
    states(model, [encode(tok, messages(recs[pick[0]], variant))], "cpu")      # warm-up
    for k in pick:
        e = encode(tok, messages(recs[k], variant))
        t0 = time.perf_counter()
        states(model, [e], "cpu")
        times.append(time.perf_counter() - t0)
        toks.append(len(e[0]))
    import os
    return {"threads": threads, "n": n, "median_s": float(np.median(times)), "p90_s": float(np.quantile(times, 0.9)),
            "median_prompt_tokens": float(np.median(toks)), "s_per_100_tokens": float(np.median(np.array(times) / np.array(toks) * 100)),
            "load_average_at_start": os.getloadavg()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="label", choices=["label", "serve"])
    ap.add_argument("--cpu-timing", action="store_true")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    recs = records()
    out_dir = ROOT / "data" / "external" / "difficulty" / "hidden"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cpu_timing:
        r = cpu_timing(tok, recs, args.variant)
        (out_dir / "cpu_timing.json").write_text(json.dumps(r, indent=2))
        print(json.dumps(r), flush=True)
        return
    t0 = time.time()
    enc = {k: encode(tok, messages(r, args.variant)) for k, r in recs.items()}
    order = sorted(enc, key=lambda k: len(enc[k][0]))
    print(f"{len(order)} prompts encoded in {time.time() - t0:.0f}s; median {np.median([len(enc[k][0]) for k in order]):.0f} tokens", flush=True)
    device = "cuda"
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()
    acc = {f"{p}_{L}": [] for L in LAYERS for p in ("last", "mean")}
    i, done, t0 = 0, 0, time.time()
    while i < len(order):
        j, T = i, 0
        while j < len(order) and (j - i + 1) * max(T, len(enc[order[j]][0])) <= BATCH_TOKENS:
            T = max(T, len(enc[order[j]][0]))
            j += 1
        j = max(j, i + 1)
        for k, v in states(model, [enc[order[x]] for x in range(i, j)], device).items():
            acc[k].append(v)
        done += j - i
        if done // 2000 != (done - (j - i)) // 2000:
            print(f"{done}/{len(order)} in {time.time() - t0:.0f}s", flush=True)
        i = j
    name = "qwen3-0.6b" + ("" if args.variant == "label" else "_serve")
    np.savez(out_dir / f"{name}.npz", ids=np.array(order), n_tokens=np.array([len(enc[k][0]) for k in order]),
             **{k: np.concatenate(v) for k, v in acc.items()})
    print(f"saved {out_dir / name}.npz: {len(order)} prompts, layers {LAYERS}, {time.time() - t0:.0f}s on the GPU", flush=True)


if __name__ == "__main__":
    main()
