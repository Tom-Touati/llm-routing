"""Yes/No self-assessment signals: one prefill, then the next-token probability of "Yes" against "No" (no generation).

  python scripts/difficulty_models/yes_no.py [--cpu-timing]   -> data/external/difficulty/yes_no.jsonl

  ik_06       P(IK) self-assessment (Kadavath et al. 2022): Qwen3-0.6B, the labelling system prompt and chat template
              (thinking off), "Can you answer this request correctly and completely? Answer only Yes or No."
  simple_06   the same prompt with "Is this a simple request that a small assistant can handle? Answer only Yes or No."
  small_17    Qwen3-1.7B: "Could a very small (0.6B-parameter) assistant answer this request correctly? Answer only Yes or No."
  nli         zero-shot NLI encoder (MoritzLaurer/deberta-v3-base-zeroshot-v2.0, ungated): premise = the question,
              hypothesis "This is a simple request that a small language model can answer correctly."; P(entailment)
p_yes = P(Yes) / (P(Yes) + P(No)) at the assistant's first position, "Yes"/" Yes" and "No"/" No" tokens pooled; the
share of next-token mass on those tokens is kept too (yes_no_mass_*) as a sanity check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, questions  # noqa: E402
from qwen06_hidden import records  # noqa: E402

ASK = {"ik_06": ("Qwen/Qwen3-0.6B", "Can you answer this request correctly and completely? Answer only Yes or No."),
       "simple_06": ("Qwen/Qwen3-0.6B", "Is this a simple request that a small assistant can handle? Answer only Yes or No."),
       "small_17": ("Qwen/Qwen3-1.7B", "Could a very small (0.6B-parameter) assistant answer this request correctly? "
                                       "Answer only Yes or No.")}
NLI = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
HYPOTHESIS = "This is a simple request that a small language model can answer correctly."
MAX_Q_CHARS = 6000
BATCH_TOKENS = 12000


def user_turn(q: str, ask: str) -> str:
    q = q if len(q) <= MAX_Q_CHARS else q[: MAX_Q_CHARS // 2] + "\n...\n" + q[-MAX_Q_CHARS // 2:]
    return f"Here is a request:\n<<<{q}>>>\n{ask}"


def prompt_ids(tok, rec, ask) -> list[int]:
    msgs = [{"role": "system", "content": rec["system"]}] if rec.get("system") else []
    msgs.append({"role": "user", "content": user_turn(rec["user"], ask)})
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def yes_no_ids(tok):
    ids = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words
                                if len(tok.encode(w, add_special_tokens=False)) == 1})
    y, n = ids(["Yes", " Yes"]), ids(["No", " No"])
    print("yes ids", y, [tok.decode([i]) for i in y], "no ids", n, [tok.decode([i]) for i in n], flush=True)
    return y, n


@torch.no_grad()
def next_token(model, batch, device):
    n, T = len(batch), max(len(t) for t in batch)
    ids = torch.full((n, T), 0, dtype=torch.long)
    att = torch.zeros((n, T), dtype=torch.long)
    for i, t in enumerate(batch):                  # left padding: the last position is the generation point for all
        ids[i, T - len(t):] = torch.tensor(t)
        att[i, T - len(t):] = 1
    out = model(input_ids=ids.to(device), attention_mask=att.to(device), logits_to_keep=1)
    return torch.log_softmax(out.logits[:, -1].float(), -1)


def score_llm(name, recs, device="cuda", dtype=torch.float16, pick=None):
    model_id, ask = ASK[name]
    tok = AutoTokenizer.from_pretrained(model_id)
    y, n = yes_no_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    keys = pick or list(recs)
    enc = {k: prompt_ids(tok, recs[k], ask) for k in keys}
    order = sorted(keys, key=lambda k: len(enc[k]))
    out, times, i, t0 = {}, [], 0, time.time()
    while i < len(order):
        j, T = i, 0
        cap = (BATCH_TOKENS if "0.6B" in model_id else BATCH_TOKENS // 3) if device == "cuda" else 1
        while j < len(order) and (j - i + 1) * max(T, len(enc[order[j]])) <= cap:
            T = max(T, len(enc[order[j]]))
            j += 1
        j = max(j, i + 1)
        t1 = time.perf_counter()
        lp = next_token(model, [enc[order[x]] for x in range(i, j)], device)
        times.append(time.perf_counter() - t1)
        ly, ln = torch.logsumexp(lp[:, y], -1), torch.logsumexp(lp[:, n], -1)
        p = torch.sigmoid(ly - ln).cpu().numpy()
        mass = (ly.exp() + ln.exp()).cpu().numpy()
        for x, k in enumerate(order[i:j]):
            out[k] = (float(p[x]), float(mass[x]))
        if device == "cuda" and (j // 3000) != (i // 3000):
            print(f"  {name}: {j}/{len(order)} in {time.time() - t0:.0f}s", flush=True)
        i = j
    return out, times, [len(enc[k]) for k in order]


def score_nli(recs, device="cuda", pick=None):
    tok = AutoTokenizer.from_pretrained(NLI)
    model = AutoModelForSequenceClassification.from_pretrained(NLI).to(device).eval()
    ent = [i for i, l in model.config.id2label.items() if l.lower().startswith("entail")][0]
    keys = pick or list(recs)
    order = sorted(keys, key=lambda k: len(recs[k]["user"]))
    out, times, bs = {}, [], 64 if device == "cuda" else 1
    with torch.no_grad():
        for i in range(0, len(order), bs):
            ks = order[i:i + bs]
            x = tok([recs[k]["user"] for k in ks], [HYPOTHESIS] * len(ks), truncation="only_first", max_length=512,
                    padding=True, return_tensors="pt").to(device)
            t1 = time.perf_counter()
            p = torch.softmax(model(**x).logits.float(), -1)[:, ent].cpu().numpy()
            times.append(time.perf_counter() - t1)
            for k, v in zip(ks, p):
                out[k] = float(v)
    return out, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-timing", action="store_true")
    ap.add_argument("--test-only", action="store_true", help="only the fresh-test and never-used questions (and probes)")
    args = ap.parse_args()
    allrec = records()
    recs = {i: allrec[i] for i, _ in questions() if i in allrec}
    if args.test_only:
        root = Path(__file__).resolve().parents[2]
        split = json.loads((root / "data" / "more_split.json").read_text())
        ood = {json.loads(l)["id"] for l in open(root / "data" / "reserve" / "reserve_ood.jsonl", encoding="utf-8")}
        recs = {k: v for k, v in recs.items() if split.get(k) == "fresh_test" or k in ood or k.startswith("probe:")}
    if args.cpu_timing:
        torch.set_num_threads(8)
        rng = np.random.default_rng(0)
        keys = [k for k in recs if not k.startswith("probe:")]
        pick = [keys[i] for i in rng.choice(len(keys), 50, replace=False)]
        res = {"threads": 8, "n": 50, "load_average_at_start": os.getloadavg()}
        for name in ("ik_06", "small_17"):
            _, t, lens = score_llm(name, recs, device="cpu", dtype=torch.float32, pick=pick)
            res[ASK[name][0]] = {"median_s": float(np.median(t)), "p90_s": float(np.quantile(t, .9)),
                                 "median_prompt_tokens": float(np.median(lens))}
        _, t = score_nli(recs, device="cpu", pick=pick)
        res[NLI] = {"median_s": float(np.median(t)), "p90_s": float(np.quantile(t, .9))}
        (OUT_DIR / "hidden" / "yes_no_cpu_timing.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res), flush=True)
        return
    rows = {k: {"id": k} for k in recs}
    out_path = OUT_DIR / ("yes_no_test.jsonl" if args.test_only else "yes_no.jsonl")

    def save():                                    # after every variant: a later out-of-memory loses nothing
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows.values():
                f.write(json.dumps(r) + "\n")
    t0 = time.time()
    sc, _ = score_nli(recs)
    for k, v in sc.items():
        rows[k]["nli"] = v
    print(f"nli: {len(sc)} in {time.time() - t0:.0f}s; mean {np.mean(list(sc.values())):.3f}", flush=True)
    save()
    for name in ASK:
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        t0 = time.time()
        sc, _, _ = score_llm(name, recs)
        for k, (pv, m) in sc.items():
            rows[k][name] = pv
            rows[k][f"yes_no_mass_{name}"] = m
        print(f"{name}: {len(sc)} in {time.time() - t0:.0f}s; mean p_yes {np.mean([v[0] for v in sc.values()]):.3f}, "
              f"mean Yes+No mass {np.mean([v[1] for v in sc.values()]):.3f}", flush=True)
        save()
    print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
