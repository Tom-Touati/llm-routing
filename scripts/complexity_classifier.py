"""Score questions with NVIDIA's prompt-task-and-complexity classifier (DeBERTa-v3-base; NVIDIA Open Model License).

  .venv_bert/bin/python scripts/complexity_classifier.py   -> data/external/nv_complexity.jsonl

Model code as published on the model card (huggingface.co/nvidia/prompt-task-and-complexity-classifier). Scores every
first-wave question, the second-wave questions, the OOD reserve, the reserve_in sample and the demo probes. Output per
question: task type, the six complexity dimensions and the overall prompt complexity score (0-1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
REPO = "nvidia/prompt-task-and-complexity-classifier"
DIMS = ("creativity_scope", "reasoning", "contextual_knowledge", "number_of_few_shots", "domain_knowledge",
        "no_label_reason", "constraint_ct")
PROBES = ["create a list in python with the numbers 1 to 5", "write a python function that adds two numbers",
          "how do I reverse a string in python?",
          "write a python function that returns the n-th Fibonacci number using memoization",
          "write a function that finds the longest palindromic substring in O(n) time (Manacher's algorithm)",
          "i love toast", "What is the capital of Canada?"]


class MeanPooling(nn.Module):
    def forward(self, h, mask):
        m = mask.unsqueeze(-1).expand(h.size()).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)


class CustomModel(nn.Module, PyTorchModelHubMixin):
    """As on the model card: a DeBERTa backbone, mean pooling and one linear head per target."""

    def __init__(self, target_sizes, task_type_map, weights_map, divisor_map):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("microsoft/DeBERTa-v3-base")
        self.target_sizes = list(target_sizes.values())
        self.task_type_map, self.weights_map, self.divisor_map = task_type_map, weights_map, divisor_map
        for i, sz in enumerate(self.target_sizes):
            self.add_module(f"head_{i}", nn.Sequential())
            getattr(self, f"head_{i}").add_module("fc", nn.Linear(self.backbone.config.hidden_size, sz))
        self.pool = MeanPooling()

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = self.pool(h, attention_mask)
        return [getattr(self, f"head_{i}")(x) for i in range(len(self.target_sizes))]

    def scores(self, logits) -> dict:
        out = {}
        tt = torch.softmax(logits[0], 1)
        out["task_type"] = [self.task_type_map[str(i)] for i in tt.argmax(1).tolist()]
        out["task_type_prob"] = tt.max(1).values.tolist()
        for k, name in enumerate(DIMS, start=1):
            p = torch.softmax(logits[k], 1).cpu().numpy()
            s = (p * np.array(self.weights_map[name])).sum(1) / self.divisor_map[name]
            if name == "number_of_few_shots":
                s = np.where(s >= 0.05, s, 0.0)
            out[name] = s.tolist()
        out["prompt_complexity_score"] = (0.35 * np.array(out["creativity_scope"]) + 0.25 * np.array(out["reasoning"])
                                          + 0.15 * np.array(out["constraint_ct"]) + 0.15 * np.array(out["domain_knowledge"])
                                          + 0.05 * np.array(out["contextual_knowledge"])
                                          + 0.05 * np.array(out["number_of_few_shots"])).tolist()
        return out


def items():
    def rows(path, keep=None):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if keep is None or r["id"] in keep:
                yield r["id"], r["user"]
    sample = {l.strip() for l in open(ROOT / "data" / "reserve" / "reserve_in_sample_ids.txt") if l.strip()}
    wave2 = {l.strip() for l in open(ROOT / "data" / "more_ids_4000.txt") if l.strip()}
    yield from rows(ROOT / "data" / "benchmark.jsonl")
    yield from rows(ROOT / "data" / "benchmark_more.jsonl", wave2)
    yield from rows(ROOT / "data" / "reserve" / "reserve_ood.jsonl")
    yield from rows(ROOT / "data" / "reserve" / "reserve_in.jsonl", sample)
    for i, p in enumerate(PROBES):
        yield f"probe:{i}", p


def main():
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import snapshot_download

    with ThreadPoolExecutor(2) as ex:                     # the classifier and the backbone it builds on, in parallel
        list(ex.map(snapshot_download, [REPO, "microsoft/DeBERTa-v3-base"]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("microsoft/DeBERTa-v3-base")
    model = CustomModel.from_pretrained(REPO)            # init arguments come from the repo's config.json
    model.eval().to(dev)
    todo = list(dict(items()).items())
    out = ROOT / "data" / "external" / "nv_complexity.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    todo.sort(key=lambda kv: len(kv[1]))                     # similar lengths per batch: less padding
    with open(out, "w", encoding="utf-8") as f, torch.inference_mode():
        for s in range(0, len(todo), 64):
            chunk = todo[s:s + 64]
            enc = tok([t for _, t in chunk], return_tensors="pt", max_length=512, padding=True, truncation=True).to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                sc = model.scores(model(enc["input_ids"], enc["attention_mask"]))
            for k, (i, _) in enumerate(chunk):
                f.write(json.dumps({"id": i, **{key: (v[k] if isinstance(v[k], str) else round(float(v[k]), 4))
                                               for key, v in sc.items()}}) + "\n")
            if s % 3200 == 0:
                print(f"{s + len(chunk)}/{len(todo)}", flush=True)
    print(f"scored {len(todo)} -> {out}")


if __name__ == "__main__":
    sys.exit(main())
