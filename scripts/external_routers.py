"""Run published, untuned routers over the benchmark and store their per-prompt outputs.

  routellm   RouteLLM's classifier router (routellm/bert_gpt4_augmented; XLM-RoBERTa-base, Apache-2.0).
             Score = RouteLLM's "strong win rate" = 1 - (p[1] + p[2]) after softmax (routers.py, BERTRouter).
             CPU only; no OpenAI key needed because we call the checkpoint directly.
  arch       Arch-Router-1.5B (katanemo, research licence: used here only as an evaluation baseline).
             Routes = our 8 use-case descriptions; prompt template verbatim from the model card; greedy.
             Needs llama-server serving katanemo/Arch-Router-1.5B.gguf on --url.

Outputs: data/external/routellm_bert.jsonl {id, score}; data/external/arch_router.jsonl {id, route, raw, ok}

  python scripts/external_routers.py routellm
  python scripts/external_routers.py arch --url http://127.0.0.1:8096
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_router.io_utils import append_jsonl, done_keys, load_yaml, read_jsonl  # noqa: E402

OUT = ROOT / "data" / "external"

# Verbatim from the katanemo/Arch-Router-1.5B model card (whitespace preserved).
TASK_INSTRUCTION = """
You are a helpful assistant designed to find the best suited route.
You are provided with route description within <routes></routes> XML tags:
<routes>

{routes}

</routes>

<conversation>

{conversation}

</conversation>
"""

FORMAT_PROMPT = """
Your task is to decide which route is best suit with user intent on the conversation in <conversation></conversation> XML tags.  Follow the instruction:
1. If the latest intent from user is irrelevant or user intent is full filled, response with other route {"route": "other"}.
2. You must analyze the route descriptions and find the best match route for user latest intent.
3. You only response the name of the route that best matches the user's request, use the exact name in the <routes></routes>.

Based on your analysis, provide your response in the following JSON formats if you decide to match any route:
{"route": "route_name"}
"""


def prompts(ids_file: str | None):
    keep = None
    if ids_file:
        keep = {l.strip() for l in open(ids_file, encoding="utf-8") if l.strip()}
    for bench in ("benchmark.jsonl", "fresh_set.jsonl"):
        for r in read_jsonl(ROOT / "data" / bench):
            if keep is None or r["id"] in keep or bench == "fresh_set.jsonl":
                yield r


def run_routellm(ids_file: str | None, batch: int = 16):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    repo, rev = "routellm/bert_gpt4_augmented", "86237e3df400762178ea98379477b8296e66d5e4"
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(repo, revision=rev, num_labels=3).eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = OUT / "routellm_bert.jsonl"
    done = {k[0] for k in done_keys(out, ("id",))}
    todo = [r for r in prompts(ids_file) if r["id"] not in done]
    print(f"routellm: {len(todo)} prompts", flush=True)
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        with torch.no_grad():
            enc = tok([r["user"] for r in chunk], return_tensors="pt", padding=True, truncation=True)
            probs = torch.softmax(model(**enc).logits.float(), dim=-1)
            scores = (1.0 - probs[:, -2:].sum(dim=-1)).tolist()
        append_jsonl(out, [{"id": r["id"], "score": s} for r, s in zip(chunk, scores)])
        if (i // batch) % 20 == 0:
            print(f"routellm {i + len(chunk)}/{len(todo)}", flush=True)
    print("routellm done", flush=True)


def parse_route(text: str, valid: set[str]) -> tuple[str, bool]:
    t = text.strip().replace("'", '"')
    t = re.sub(r"^```(?:json)?|```$", "", t).strip()
    m = re.search(r"\{.*?\}", t, re.S)
    try:
        route = json.loads(m.group(0)).get("route") if m else None
    except json.JSONDecodeError:
        route = None
    if isinstance(route, str) and (route in valid or route == "other"):
        return route, True
    return "other", False


def run_arch(url: str, ids_file: str | None, workers: int = 16):
    import requests

    ucs = load_yaml(ROOT / "configs" / "use_cases.yaml")["use_cases"]
    route_config = [{"name": k, "description": v["description"]} for k, v in ucs.items()]
    valid = set(ucs)
    out = OUT / "arch_router.jsonl"
    done = {k[0] for k in done_keys(out, ("id",))}
    todo = [r for r in prompts(ids_file) if r["id"] not in done]
    print(f"arch: {len(todo)} prompts", flush=True)
    sess = requests.Session()

    def one(r):
        conv = [{"role": "user", "content": r["user"][:6000]}]
        content = TASK_INSTRUCTION.format(routes=json.dumps(route_config), conversation=json.dumps(conv)) + FORMAT_PROMPT
        body = {"messages": [{"role": "user", "content": content}], "temperature": 0.0, "top_k": 1, "top_p": 1.0,
                "repeat_penalty": 1.0, "seed": 0, "max_tokens": 64}
        for _ in range(3):
            try:
                resp = sess.post(f"{url}/v1/chat/completions", json=body, timeout=300)
                resp.raise_for_status()
                raw = resp.json()["choices"][0]["message"]["content"] or ""
                route, ok = parse_route(raw, valid)
                return {"id": r["id"], "route": route, "raw": raw[:200], "ok": ok}
            except Exception:
                continue
        return None

    buf = []
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, todo):
            if res:
                buf.append(res)
            if len(buf) >= 50:
                append_jsonl(out, buf)
                buf = []
    if buf:
        append_jsonl(out, buf)
    print("arch done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["routellm", "arch"])
    ap.add_argument("--url")
    ap.add_argument("--ids-file", default=str(ROOT / "data" / "main_ids.txt"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "routellm":
        run_routellm(a.ids_file)
    else:
        run_arch(a.url, a.ids_file)


if __name__ == "__main__":
    main()
