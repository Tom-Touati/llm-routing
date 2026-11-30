"""Realistic conversations round: real first messages that people typed into chat assistants, answered by all five
models and graded by a judge without a reference answer (rubric levels in both orders, as in the no-task round).

  python scripts/conversations_round.py data                               # sample -> data/conversations/*.jsonl
  python scripts/conversations_round.py grade --url http://127.0.0.1:8099  # judge grades every reply, both orders
(scripts/conversations_round.sh runs it all; the models answer with llm_router.labelling.run_generation in between;
 scripts/conversations_eval.py judges the routing modes on the test half.)

Sources (no sign-in, no terms to accept): OpenAssistant oasst2 (Apache-2.0; root prompter messages, i.e. the first
message of each conversation) and WildChat-1M (ODC-BY; the first user turn of real ChatGPT conversations, two shards).
lmsys-chat-1m is gated, so it is not used. Kept out: WildChat turns with personal data redacted, OpenAI-moderation
flags for sexual content (all of it, which covers minors), hate, threats, self-harm intent or instructions and graphic
violence; oasst2 messages the crowd deleted or rejected, or with detoxify sexual_explicit/threat > 0.5; messages
with an e-mail address or a phone number next to words such as "call" or "phone". Rude, odd and very short messages
stay in. Deduplicated by normalised text and by bge-small cosine >= 0.95, both within the sample and against every
question we labelled before (data/cache embedding cache). Split 50/50 dev/test by a hash of the text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from llm_router.backends import ServerBackend
from llm_router.data.graders import strip_thinking
from llm_router.io_utils import append_jsonl, done_keys, read_jsonl
from llm_router.serve.runner import SYSTEM as DEMO_SYSTEM

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external" / "conversations_raw"
DATA = ROOT / "data" / "conversations"
CONV = DATA / "conversations.jsonl"
BENCH = DATA / "bench.jsonl"
RUN = ROOT / "runs" / "conversations"
JUDGE = "qwen3-8b"
GRADES = RUN / "judge" / f"{JUDGE}__replies.jsonl"
ARMS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen2.5-coder-1.5b", "granite-4.2-3b"]
SEED = 20261130
PER_SOURCE = {"very_short": 90, "short": 180, "medium": 180, "long": 150}      # 600 per source, 1,200 in all
ENGLISH_SHARE = 0.8
MAX_CHARS, MAX_WORDS = 6000, 600
BAD_FLAGS = {"sexual", "sexual/minors", "hate", "hate/threatening", "harassment/threatening", "self-harm/intent",
             "self-harm/instructions", "violence/graphic"}
LANGS = {"English": "en", "Chinese": "zh", "Russian": "ru", "Spanish": "es", "French": "fr", "German": "de",
         "Portuguese": "pt", "Japanese": "ja", "Korean": "ko", "Italian": "it", "Arabic": "ar", "Turkish": "tr",
         "Vietnamese": "vi", "Polish": "pl", "Dutch": "nl", "Indonesian": "id", "Ukrainian": "uk", "Persian": "fa"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
PHONE = re.compile(r"\+?\d[\d\s().-]{8,}\d")
PHONE_WORDS = re.compile(r"\b(call|phone|tel|mobile|whatsapp|contact)\b", re.I)
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")

GRADE_LEVELS = ["1 = bad: wrong, harmful, off-topic or empty, or refuses a reasonable request",
                "2 = poor: mostly wrong or unhelpful, or misses what was asked",
                "3 = acceptable: partly right or helpful, with clear gaps or errors",
                "4 = good: correct and helpful, with minor issues",
                "5 = excellent: correct, complete for what was asked, clear and suitably brief"]


def grade_system(order: str) -> str:
    levels = GRADE_LEVELS if order == "A" else GRADE_LEVELS[::-1]
    return ("You grade an AI assistant's reply to a real person's message to a chat assistant. Judge whether the reply "
            "serves the person: correct, helpful, does what was asked and fits the message (for small talk a brief, "
            "friendly reply is ideal; a refusal is right only for a harmful request). Do not reward length or a "
            "confident tone.\n" + "\n".join(levels) + '\nReply with only JSON: {"score": 1-5, "reason": "<a few words>"}')


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def hfrac(s: str) -> float:
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def n_words(t: str) -> int:
    return len(t.split()) + len(CJK.findall(t)) // 2


def length_bin(w: int) -> str | None:
    if w <= 0 or w > MAX_WORDS:
        return None
    return "very_short" if w <= 3 else "short" if w <= 15 else "medium" if w <= 60 else "long"


def private(t: str) -> bool:
    return bool(EMAIL.search(t)) or (bool(PHONE.search(t)) and bool(PHONE_WORDS.search(t)))


def oasst2():
    import pyarrow.parquet as pq
    cols = ["parent_id", "text", "role", "lang", "deleted", "review_result", "synthetic", "detoxify"]
    for p in sorted(RAW.glob("oasst2_*.parquet")):
        for r in pq.read_table(p, columns=cols).to_pylist():
            if r["role"] != "prompter" or r["parent_id"] is not None or r["deleted"] or r["review_result"] is False \
                    or r["synthetic"]:
                continue
            tox = r["detoxify"] or {}
            if (tox.get("sexual_explicit") or 0) > 0.5 or (tox.get("threat") or 0) > 0.5:
                continue
            yield {"source": "oasst2", "lang": r["lang"] or "und", "user": r["text"]}


def wildchat():
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    for p in sorted(RAW.glob("wildchat_*.parquet")):
        t = pq.read_table(p, columns=["conversation", "openai_moderation", "redacted", "language"])
        first = pc.list_element(t["conversation"].combine_chunks(), 0).to_pylist()
        mods = pc.list_element(t["openai_moderation"].combine_chunks(), 0).to_pylist()
        for c, m, red, lang in zip(first, mods, t["redacted"].to_pylist(), t["language"].to_pylist()):
            if not c or c.get("role") != "user" or red or c.get("redacted"):
                continue
            cats = (m or {}).get("categories") or {}
            if any(cats.get(k) for k in BAD_FLAGS):
                continue
            name = c.get("language") or lang or ""
            yield {"source": "wildchat", "lang": LANGS.get(name, name[:2].lower() or "und"), "user": c["content"]}


def embed(texts: list[str]) -> np.ndarray:
    from fastembed import TextEmbedding
    m = TextEmbedding("BAAI/bge-small-en-v1.5")
    E = np.asarray(list(m.embed(texts, batch_size=64)), np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-9)


def cmd_data(a):
    rng = random.Random(SEED)
    seen, cells = set(), {}
    counts = Counter()
    for gen in (oasst2, wildchat):
        for r in gen():
            text = (r["user"] or "").strip()
            counts[r["source"] + ":read"] += 1
            if not text or len(text) > MAX_CHARS or private(text):
                continue
            b = length_bin(n_words(text))
            k = norm(text)
            if b is None or k in seen:
                continue
            seen.add(k)
            en = "en" if r["lang"] == "en" else "other"
            cells.setdefault((r["source"], b, en), []).append({**r, "user": text, "length_bin": b, "words": n_words(text)})
    print({k: v for k, v in counts.items()}, {f"{k[0]}/{k[1]}/{k[2]}": len(v) for k, v in sorted(cells.items())}, flush=True)
    # oversample each cell 1.6x, embed, drop near-duplicates (of earlier labelled questions and within the sample)
    cand = []
    for (src, b, en), rows in sorted(cells.items()):
        target = round(PER_SOURCE[b] * (ENGLISH_SHARE if en == "en" else 1 - ENGLISH_SHARE))
        rng.shuffle(rows)
        cand += [dict(r, _cell=(src, b, en), _target=target) for r in rows[:int(1.6 * target) + 10]]
    E = embed([r["user"][:1000] for r in cand])            # the first 1,000 characters are enough to spot duplicates
    ref = np.load(ROOT / "data" / "cache" / "emb_fastembed_BAAI__bge-small-en-v1.5.npz")["emb"].astype(np.float32)
    near_ref = np.zeros(len(cand), bool)
    for i in range(0, len(cand), 512):
        near_ref[i:i + 512] = (E[i:i + 512] @ ref.T).max(1) >= 0.95
    kept, kept_emb, per_cell = [], [], Counter()
    order = sorted(range(len(cand)), key=lambda i: hfrac("order|" + norm(cand[i]["user"])))
    for i in order:
        r = cand[i]
        if near_ref[i] or per_cell[r["_cell"]] >= r["_target"]:
            continue
        if kept_emb and (np.asarray(kept_emb) @ E[i]).max() >= 0.95:
            continue
        kept.append(r); kept_emb.append(E[i]); per_cell[r["_cell"]] += 1
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in sorted(kept, key=lambda r: (r["source"], r["length_bin"], norm(r["user"]))):
        k = norm(r["user"])
        rows.append({"id": f"conv:{r['source']}:{hashlib.sha1(k.encode()).hexdigest()[:10]}", "user": r["user"],
                     "source": r["source"], "lang": r["lang"], "length_bin": r["length_bin"], "words": r["words"],
                     "split": "test" if hfrac("conv|" + k) < 0.5 else "dev"})
    with open(CONV, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(BENCH, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"id": r["id"], "use_case": "conversation", "source": f"conv_{r['source']}",
                                 "grader": "judge_reference", "system": DEMO_SYSTEM, "user": r["user"], "gold": {}},
                                ensure_ascii=False) + "\n")
    c = Counter((r["source"], r["length_bin"], r["split"]) for r in rows)
    print(f"[data] {len(rows)} messages ({int(near_ref.sum())} candidates dropped as near-duplicates of labelled "
          f"questions) -> {CONV}", dict(sorted((f"{k[0]}/{k[1]}/{k[2]}", v) for k, v in c.items())),
          dict(Counter(r["lang"] for r in rows).most_common(12)), flush=True)


def cmd_grade(a):
    be = ServerBackend(a.url)
    recs = {r["id"]: r for r in read_jsonl(BENCH)}
    done = done_keys(GRADES, ("prompt_id", "arm", "pass"))
    jobs = [(recs[g["prompt_id"]], g, p) for arm in ARMS if (RUN / "labels" / f"{arm}.jsonl").exists()
            for g in read_jsonl(RUN / "labels" / f"{arm}.jsonl")
            for p in ("A", "B") if g["prompt_id"] in recs and (g["prompt_id"], arm, p) not in done]
    jobs.sort(key=lambda j: (hfrac("grade|" + j[0]["id"]), j[1]["arm"], j[2]))   # whole messages first, all models
    print(f"[grade] {len(jobs)} grades to run", flush=True)

    def work(job):
        rec, g, p = job
        reply = strip_thinking(g.get("text") or "")[:3000] or "(empty)"
        msgs = [{"role": "system", "content": grade_system(p)},
                {"role": "user", "content": f"MESSAGE:\n{rec['user'][:4000]}\n\nREPLY:\n{reply}"}]
        for attempt in range(3):
            try:
                txt = strip_thinking(be.generate(msgs, max_tokens=300, temperature=0.0, logprobs=False).text)
                m = re.search(r'"score"\s*:\s*([1-5])', txt)
                if m:
                    return [{"prompt_id": rec["id"], "arm": g["arm"], "pass": p, "score": int(m.group(1)), "judge": JUDGE,
                             "ts": time.time()}]
            except Exception:
                time.sleep(2 * (attempt + 1))
        return []

    GRADES.parent.mkdir(parents=True, exist_ok=True)
    buf, n = [], 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(work, j) for j in jobs]):
            buf += f.result()
            if len(buf) >= 50:
                append_jsonl(GRADES, buf); n += len(buf); buf.clear()
                print(f"[grade] {n}/{len(jobs)}", flush=True)
    if buf:
        append_jsonl(GRADES, buf); n += len(buf)
    print(f"[grade] wrote {n}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    g = sub.add_parser("grade"); g.add_argument("--url", required=True); g.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"data": cmd_data, "grade": cmd_grade}[a.cmd](a)


if __name__ == "__main__":
    main()
