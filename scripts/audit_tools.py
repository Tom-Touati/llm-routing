"""Gold audit of the local judge's requirement analysis by an independent stronger annotator
(Claude subagents, offline, optional: not part of the reproducible pipeline).

  sample     reports/audit/batch_<k>.jsonl: stratified answers with the question, the local
             judge's requirements and the answer. The local verdicts are kept separately in
             reports/audit/local_verdicts.jsonl, so annotators work blind.
  agreement  compares reports/audit/claude_<k>.jsonl (annotator output, same schema as grades:
             {prompt_id, arm, items: [{id, verdict, hallucinated, vague}], decomposition_ok, missing_requirements})
             with the local verdicts -> reports/audit/agreement.json

  python scripts/audit_tools.py sample --n 150 --batches 3
  python scripts/audit_tools.py agreement
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_router.io_utils import read_jsonl, write_jsonl  # noqa: E402

AUDIT = ROOT / "reports" / "audit"


def sample(n: int, batches: int):
    bench = {r["id"]: r for r in read_jsonl(ROOT / "data" / "benchmark.jsonl")}
    decomp = {r["prompt_id"]: r for r in read_jsonl(ROOT / "runs" / "facets" / "decomp.jsonl")}
    grades = list(read_jsonl(ROOT / "runs" / "facets" / "grades.jsonl"))
    texts = {}
    for arm in {g["arm"] for g in grades}:
        for g in read_jsonl(ROOT / "runs" / "labels" / f"{arm}.jsonl"):
            texts[(g["prompt_id"], arm)] = g["text"]
    by_uc = defaultdict(list)
    for g in sorted(grades, key=lambda g: hashlib.sha1(f"audit:{g['prompt_id']}:{g['arm']}".encode()).hexdigest()):
        by_uc[g["use_case"]].append(g)
    per = max(1, n // len(by_uc))
    chosen = [g for gs in by_uc.values() for g in gs[:per]]
    AUDIT.mkdir(parents=True, exist_ok=True)
    write_jsonl(AUDIT / "local_verdicts.jsonl", [{"prompt_id": g["prompt_id"], "arm": g["arm"], "items": g["items"]} for g in chosen])
    rows = []
    for g in chosen:
        rec = bench[g["prompt_id"]]
        rows.append({"prompt_id": g["prompt_id"], "arm": g["arm"], "use_case": rec["use_case"],
                     "instructions": rec.get("system", "")[:2500], "request": rec["user"][:6000],
                     "reference": rec["gold"].get("references") or rec["gold"].get("answers") or rec["gold"].get("value")
                     or rec["gold"].get("letter") or None,
                     "requirements": decomp[g["prompt_id"]]["requirements"], "answer": texts[(g["prompt_id"], g["arm"])][:3500]})
    for k in range(batches):
        write_jsonl(AUDIT / f"batch_{k}.jsonl", rows[k::batches])
    print(f"wrote {len(rows)} items in {batches} batches")


def agreement():
    local = {(r["prompt_id"], r["arm"]): r for r in read_jsonl(AUDIT / "local_verdicts.jsonl")}
    claude = [r for p in sorted(AUDIT.glob("claude_*.jsonl")) for r in read_jsonl(p)]
    pairs = Counter()
    n_items = agree_v = agree_h = agree_vg = 0
    decomp_ok = []
    for c in claude:
        l = local.get((c["prompt_id"], c["arm"]))
        if not l:
            continue
        decomp_ok.append(bool(c.get("decomposition_ok", True)))
        lv = {it["id"]: it for it in l["items"]}
        for it in c.get("items", []):
            if it["id"] not in lv:
                continue
            n_items += 1
            pairs[(lv[it["id"]]["verdict"], it["verdict"])] += 1
            agree_v += lv[it["id"]]["verdict"] == it["verdict"]
            agree_h += bool(lv[it["id"]]["hallucinated"]) == bool(it["hallucinated"])
            agree_vg += bool(lv[it["id"]]["vague"]) == bool(it["vague"])
    labels = ["addressed", "partial", "missed"]
    tot = sum(pairs.values()) or 1
    po = sum(pairs[(a, a)] for a in labels) / tot
    pe = sum((sum(pairs[(a, b)] for b in labels) / tot) * (sum(pairs[(b, a)] for b in labels) / tot) for a in labels)
    res = {"n_answers": len(decomp_ok), "n_requirements": n_items,
           "decomposition_judged_ok": sum(decomp_ok) / max(len(decomp_ok), 1),
           "verdict_agreement": agree_v / max(n_items, 1), "verdict_kappa": (po - pe) / (1 - pe) if pe < 1 else None,
           "hallucination_flag_agreement": agree_h / max(n_items, 1), "vague_flag_agreement": agree_vg / max(n_items, 1),
           "confusion_local_vs_claude": {f"{a}->{b}": pairs[(a, b)] for a in labels for b in labels}}
    (AUDIT / "agreement.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sample", "agreement"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--batches", type=int, default=3)
    a = ap.parse_args()
    sample(a.n, a.batches) if a.what == "sample" else agreement()


if __name__ == "__main__":
    main()
