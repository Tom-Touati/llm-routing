"""Run the published routers over the benchmark and store their outputs.

  routellm  RouteLLM's released classifier (CPU, transformers): P(strong model wins) per prompt
            -> data/external/routellm_bert.jsonl
  arch      Arch-Router-1.5B via llama-server (OpenAI-compatible), routes = our 8 use cases
            -> data/external/arch_router.jsonl

Recipes follow the published sources: RouteLLM routers.py BERTRouter (score = 1 - p[1] - p[2],
raw prompt, truncation at 512 tokens, last user turn only); Arch-Router model card prompt template
verbatim, greedy decoding, {"route": ...} parsing with "other" for no match.

  python scripts/external_routers.py routellm --ids-file data/main_ids.txt
  python scripts/external_routers.py arch --url http://127.0.0.1:8095 --ids-file data/main_ids.txt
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

ROUTELLM_REPO = "routellm/bert_gpt4_augmented"
ROUTELLM_REV = "86237e3df400762178ea98379477b8296e66d5e4"

# Verbatim from the katanemo/Arch-Router-1.5B model card (including its spacing).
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


def load_prompts(bench, ids_file):
    recs = [r for b in bench for r in read_jsonl(b)]
    if ids_file:
        keep = {l.strip() for l in open(ids_file, encoding="utf-8") if l.strip()}
        recs = [r for r in recs if r["id"] in keep]
    return recs


def run_routellm(recs, out):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    done = {k[0] for k in done_keys(out, ("prompt_id",))}
    recs = [r for r in recs if r["id"] not in done]
    tok = AutoTokenizer.from_pretrained(ROUTELLM_REPO, revision=ROUTELLM_REV)
    model = AutoModelForSequenceClassification.from_pretrained(ROUTELLM_REPO, revision=ROUTELLM_REV, num_labels=3).eval()
    buf = []
    with torch.no_grad():
        for i, r in enumerate(recs):
            enc = tok([r["user"]], return_tensors="pt", padding=True, truncation=True)
            probs = torch.softmax(model(**enc).logits.float(), dim=-1)[0]
            buf.append({"prompt_id": r["id"], "strong_win": float(1.0 - probs[-2:].sum())})
            if len(buf) >= 100:
                append_jsonl(out, buf)
                buf.clear()
                print(f"routellm {i + 1}/{len(recs)}", flush=True)
    if buf:
        append_jsonl(out, buf)


def arch_prompt(routes: dict[str, str], question: str) -> str:
    route_config = [{"name": n, "description": d} for n, d in routes.items()]
    conversation = [{"role": "user", "content": question}]
    return TASK_INSTRUCTION.format(routes=json.dumps(route_config), conversation=json.dumps(conversation)) + FORMAT_PROMPT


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


def run_arch(recs, out, url, workers):
    import requests

    ucs = load_yaml(ROOT / "configs" / "use_cases.yaml")["use_cases"]
    routes = {k: v["description"] for k, v in ucs.items()}
    done = {k[0] for k in done_keys(out, ("prompt_id",))}
    recs = [r for r in recs if r["id"] not in done]
    sess = requests.Session()

    def work(r):
        payload = {"model": "arch-router",
                   "messages": [{"role": "user", "content": arch_prompt(routes, r["user"][:6000])}],
                   "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0, "seed": 0,
                   "max_tokens": 64, "cache_prompt": False}
        for _ in range(3):
            try:
                resp = sess.post(f"{url}/v1/chat/completions", json=payload, timeout=120).json()
                raw = resp["choices"][0]["message"]["content"]
                route, ok = parse_route(raw, set(routes))
                return {"prompt_id": r["id"], "route": route, "parsed": ok, "raw": raw[:200]}
            except Exception:
                continue
        return {"prompt_id": r["id"], "route": "other", "parsed": False, "raw": "error"}

    buf = []
    with ThreadPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(work, recs)):
            buf.append(res)
            if len(buf) >= 100:
                append_jsonl(out, buf)
                buf.clear()
                print(f"arch {i + 1}/{len(recs)}", flush=True)
    if buf:
        append_jsonl(out, buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["routellm", "arch"])
    ap.add_argument("--bench", nargs="+", default=[str(ROOT / "data" / "benchmark.jsonl")])
    ap.add_argument("--ids-file")
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    recs = load_prompts(a.bench, a.ids_file)
    out_dir = ROOT / "data" / "external"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.which == "routellm":
        run_routellm(recs, out_dir / "routellm_bert.jsonl")
    else:
        run_arch(recs, out_dir / "arch_router.jsonl", a.url, a.workers)


if __name__ == "__main__":
    main()
