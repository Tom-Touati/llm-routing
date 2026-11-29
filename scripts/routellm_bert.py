"""RouteLLM's BERT classifier retrained on our labels (gap 6), 5-fold out-of-fold scores.

Input: runs/routellm/bert_data.jsonl ({id, text, label, fold}; label = strong wins 1 / weak wins 0 / tie 0.5), written
by `python scripts/routellm_bert.py --export` on the workstation (same prompts and folds as scripts/cv_lab.py).
Training (GPU box, separate venv with torch + transformers): bert-base-uncased + one logit, binary cross-entropy on the
soft label, 3 epochs, lr 2e-5, max 256 tokens, batch 16 (RouteLLM Sec. 4.1 uses a BERT-base classifier).
Output: runs/routellm/bert_oof.npz (ids, score = P(strong wins)).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def export():
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import cv_lab
    from llm_router.routers.routellm_local import strong_wins

    pool, data = cv_lab.load("auto_only")
    d2 = data.select_arms(["qwen3-0.6b", "qwen3-4b"])
    groups = cv_lab.dup_groups(data.emb_q)
    folds = cv_lab.make_folds(data.ids, np.array([f"{u}|{s}" for u, s in zip(data.use_case, data.source)]), groups, 5)
    y = strong_wins(d2.Q, 0, 1)
    out = ROOT / "runs" / "routellm"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bert_data.jsonl", "w", encoding="utf-8") as f:
        for i, t, l, k in zip(d2.ids, d2.texts, y, folds):
            f.write(json.dumps({"id": str(i), "text": t, "label": float(l), "fold": int(k)}, ensure_ascii=False) + "\n")
    print(f"exported {len(d2)} rows")


def train():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = [json.loads(l) for l in open(ROOT / "runs" / "routellm" / "bert_data.jsonl", encoding="utf-8")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    scores = {}
    for k in sorted({r["fold"] for r in rows}):
        tr = [r for r in rows if r["fold"] != k]
        te = [r for r in rows if r["fold"] == k]
        torch.manual_seed(0)
        model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=1).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        scaler = torch.amp.GradScaler(enabled=dev == "cuda")
        model.train()
        for ep in range(3):
            order = np.random.default_rng(ep).permutation(len(tr))
            for s in range(0, len(order), 16):
                b = [tr[j] for j in order[s:s + 16]]
                enc = tok([r["text"] for r in b], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
                y = torch.tensor([r["label"] for r in b], dtype=torch.float32, device=dev)
                with torch.autocast(device_type="cuda", enabled=dev == "cuda"):
                    logit = model(**enc).logits.squeeze(-1)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        model.eval()
        with torch.no_grad():
            for s in range(0, len(te), 64):
                b = te[s:s + 64]
                enc = tok([r["text"] for r in b], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
                p = torch.sigmoid(model(**enc).logits.squeeze(-1).float()).cpu().numpy()
                scores.update({r["id"]: float(v) for r, v in zip(b, p)})
        print(f"fold {k} done", flush=True)
        del model
        torch.cuda.empty_cache()
    ids = list(scores)
    np.savez(ROOT / "runs" / "routellm" / "bert_oof.npz", ids=np.asarray(ids), score=np.asarray([scores[i] for i in ids]))
    print("BERT_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    export() if a.export else train()
