"""Locked reserve of unseen questions, kept for confirming promising candidates (user request, 2026-11-29).

  reserve_in.jsonl    more questions from the 16 auto-graded sources, excluding every question of the first and
                      second waves (data/benchmark.jsonl, data/benchmark_more.jsonl). Same distribution, new items.
  reserve_ood.jsonl   questions from datasets never used in development, graded by the existing graders:
                      OpenBookQA, CommonsenseQA, SciQ (multiple choice), SVAMP (arithmetic), HumanEval (code run
                      against tests), BoolQ (yes/no over a passage), CLINC150 (intent triage). Tests whether a router
                      generalises beyond the templates it was trained on.

Rules (data/reserve/README.md): nothing here is labelled, embedded for training, or inspected until a committed
pre-registration names the candidate and the comparison; every use is logged in data/reserve/USAGE.md.
The files are rebuilt deterministically by this script; data/reserve/MANIFEST.json holds their sha256.

  python scripts/build_reserve.py [--per-source 1500] [--per-ood 600]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_router.data import build_benchmark as BB  # noqa: E402
from llm_router.io_utils import load_yaml, read_jsonl, write_jsonl  # noqa: E402

AUTO_SOURCES = ["arc_challenge", "banking77", "bfcl_v3_ast", "finqa", "gretel_text_to_sql", "gsm8k", "hotpotqa_distractor",
                "ifeval", "liquid_structured_extraction", "mbpp", "mmlu", "squad_v1", "squad_v2", "triviaqa_nocontext",
                "wikitablequestions", "xlam_function_calling"]
SEED = 71
SYS_YN = "Answer using only the passage. Reply with only yes or no."
SYS_INTENT = ("You triage messages sent to a virtual assistant. Choose the single best intent from this list and reply with "
              "the intent name only:\n{labels}")


def _h(x: str) -> str:
    return hashlib.sha1(f"{SEED}:{x}".encode()).hexdigest()


def _mc(name, uc, question, options, correct_idx, rid, meta=None):
    letters = "ABCDE"[: len(options)]
    opts = "\n".join(f"{L}. {t}" for L, t in zip(letters, options))
    return BB._rec(name, uc, "mc_letter", BB.SYS_MC, f"{question}\n\n{opts}", {"letter": letters[correct_idx], "n_choices": len(options)},
                   rid, meta)


def ood_sources():
    from datasets import load_dataset

    def openbookqa():
        for r in load_dataset("allenai/openbookqa", "main", split="test"):
            labels = r["choices"]["label"]
            if r["answerKey"] in labels:
                yield _mc("ood_openbookqa", "general_knowledge", r["question_stem"], r["choices"]["text"],
                          labels.index(r["answerKey"]), r["id"])

    def commonsenseqa():
        for r in load_dataset("tau/commonsense_qa", split="validation"):
            labels = r["choices"]["label"]
            if r["answerKey"] in labels:
                yield _mc("ood_commonsenseqa", "general_knowledge", r["question"], r["choices"]["text"],
                          labels.index(r["answerKey"]), r["id"])

    def sciq():
        for i, r in enumerate(load_dataset("allenai/sciq", split="test")):
            opts = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
            order = sorted(range(4), key=lambda k: _h(f"sciq:{i}:{k}"))
            yield _mc("ood_sciq", "general_knowledge", r["question"], [opts[k] for k in order], order.index(0), i)

    def svamp():
        for r in load_dataset("ChilleD/SVAMP", split="test"):
            q = (r.get("Body", "") + " " + r.get("Question", "")).strip() or r.get("question_concat", "")
            yield BB._rec("ood_svamp", "analyst", "numeric", BB.SYS_NUM, q, {"value": float(r["Answer"])}, r.get("ID", q[:40]))

    def humaneval():
        for r in load_dataset("openai/openai_humaneval", split="test"):
            user = f"Complete this Python function. Reply with the full function.\n```python\n{r['prompt']}```"
            gold = {"tests": f"{r['test']}\ncheck({r['entry_point']})", "setup": ""}
            yield BB._rec("ood_humaneval", "developer", "code_exec", BB.SYS_CODE, user, gold, r["task_id"].replace("/", "_"))

    def boolq():
        for i, r in enumerate(load_dataset("google/boolq", split="validation")):
            user = f"Passage:\n{r['passage']}\n\nQuestion: {r['question']}?"
            yield BB._rec("ood_boolq", "knowledge_qa_context", "exact_match", SYS_YN, user,
                          {"answers": ["yes" if r["answer"] else "no"], "max_words": 5}, i)

    def clinc():
        ds = load_dataset("clinc/clinc_oos", "plus", split="test")
        names = ds.features["intent"].names
        sys_ = SYS_INTENT.format(labels=", ".join(names))
        for i, r in enumerate(ds):
            yield BB._rec("ood_clinc150", "triage_extraction", "label_match", sys_,
                          f"Which intent does this message belong to?\n\"{r['text']}\"",
                          {"label": names[r["intent"]], "label_names": names}, i)

    return {"ood_openbookqa": openbookqa, "ood_commonsenseqa": commonsenseqa, "ood_sciq": sciq, "ood_svamp": svamp,
            "ood_humaneval": humaneval, "ood_boolq": boolq, "ood_clinc150": clinc}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-source", type=int, default=1500)
    ap.add_argument("--per-ood", type=int, default=600)
    a = ap.parse_args()
    out = ROOT / "data" / "reserve"
    out.mkdir(parents=True, exist_ok=True)
    used = {r["id"] for p in ("benchmark.jsonl", "benchmark_more.jsonl") for r in read_jsonl(ROOT / "data" / p)}
    bcfg = load_yaml(ROOT / "configs" / "benchmark.yaml")
    dcfgs = {d["name"]: d for d in load_yaml(ROOT / "configs" / "datasets.yaml")}
    max_chars = bcfg.get("max_user_chars", 7000)
    rin, counts = [], {}
    for name in AUTO_SOURCES:
        cfg = dcfgs[name]
        recs = [r for r in BB.ADAPTERS[name](BB._load(cfg), cfg)
                if len(r["user"]) <= max_chars and len(r["user"]) + len(r["system"]) <= max_chars + 6000]
        recs = list({r["id"]: r for r in reversed(recs)}.values())[::-1]
        fresh = sorted([r for r in recs if r["id"] not in used], key=lambda r: _h(r["id"]))
        rin += fresh[: a.per_source]
        counts[name] = {"available_unused": len(fresh), "taken": min(len(fresh), a.per_source)}
        print(f"{name:30s} unused {len(fresh):6d} -> {counts[name]['taken']}", flush=True)
    rood = []
    for name, gen in ood_sources().items():
        try:
            recs = [r for r in gen() if len(r["user"]) <= max_chars]
        except Exception as e:  # noqa: BLE001
            print(f"{name}: FAILED {e!r}", flush=True)
            counts[name] = {"error": repr(e)[:200]}
            continue
        recs = list({r["id"]: r for r in recs}.values())
        recs = sorted(recs, key=lambda r: _h(r["id"]))[: a.per_ood]
        rood += recs
        counts[name] = {"taken": len(recs)}
        print(f"{name:30s} -> {len(recs)}", flush=True)
    write_jsonl(out / "reserve_in.jsonl", rin)
    write_jsonl(out / "reserve_ood.jsonl", rood)
    man = {"built_by": "scripts/build_reserve.py", "seed": SEED, "counts": counts,
           "files": {f: {"rows": n, "sha256": sha(out / f)} for f, n in (("reserve_in.jsonl", len(rin)), ("reserve_ood.jsonl", len(rood)))},
           "by_use_case": {"in": dict(Counter(r["use_case"] for r in rin)), "ood": dict(Counter(r["use_case"] for r in rood))}}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["files"], indent=1))


if __name__ == "__main__":
    main()
