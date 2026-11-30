"""Encoder-style prompt difficulty / complexity classifiers from Hugging Face, decoded as their model cards say.

  .venv_bert/bin/python scripts/difficulty_models/encoders.py <repo id | all>
  -> data/external/difficulty/<repo id with / -> __>.jsonl   (see common.py)

No `trust_remote_code`: ilya-kolchinsky/PromptComplexityEstimator's small custom head is re-implemented here from its
published modeling file (DeBERTa-v3-base, mean pooling, LayerNorm, MLP, sigmoid) and its weights loaded into it.
Inputs are truncated to 512 tokens for every model (same budget for all; most cards use 256-2048), batched by length
under a token budget; fp16 on GPU except DeBERTa-v3 models (fp32: in fp16 every output is NaN).
Skipped, with reasons: center-of-excellence/complexity_classifier (gated or removed: the Hub returns
"Invalid username or password"), CJRouter/CJ-SmartRouter-Decision (a LoRA on Qwen3.5-4B, 4.2B parameters: a
generative scorer larger than every model it would route). rohitMukhi/prompt_complexity_classifier is listed but
produces no file: its published model.safetensors (fp16) has non-finite values in all 202 tensors, so every output is
NaN at any precision (checked on CPU in fp32 with the card's own code).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from difficulty_models.common import questions, write  # noqa: E402

MAX_LEN = 512


def softmax_fields(names):
    def decode(logits):
        p = torch.softmax(logits.float(), -1).cpu().numpy()
        return [{n: float(v) for n, v in zip(names, row)} for row in p]
    return decode


def tamarillo(logits):
    p = torch.softmax(logits.float(), -1).cpu().numpy()             # 0 strong needed, 1 tie, 2 weak suffices
    return [{"p_strong": float(r[0]), "complexity": float(r[0] + 0.5 * r[1]), "p_weak_ok": float(r[2])} for r in p]


def rohit(logits):
    p = torch.softmax(logits.float(), -1).cpu().numpy()             # tier 0 low, 1 medium, 2 high
    return [{"p_low": float(r[0]), "p_medium": float(r[1]), "p_high": float(r[2]), "expected_tier": float(r[1] + 2 * r[2])} for r in p]


def s1d1(logits):
    out = logits.float().cpu()                                      # 21 raw outputs: complexity, 19 tasks, needs_tools
    c = (0.5 + 0.25 * out[:, 0]).clamp(0.01, 1.0)
    t = torch.sigmoid(out[:, 20])
    return [{"complexity": float(a), "needs_tools": float(b)} for a, b in zip(c, t)]


class IlyaEstimator(nn.Module):
    """ilya-kolchinsky/PromptComplexityEstimator, from its modeling_prompt_complexity.py (default config)."""

    def __init__(self):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained("microsoft/deberta-v3-base"))
        h = self.encoder.config.hidden_size
        self.post_ln = nn.LayerNorm(h)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, max(h // 2, 128)), nn.ReLU(), nn.Linear(max(h // 2, 128), 1),
                                  nn.Sigmoid())

    def forward(self, input_ids, attention_mask):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1).clamp_min(1e-6)
        return self.head(self.post_ln(pooled)).squeeze(-1)


def load(repo: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo)
    if repo == "ilya-kolchinsky/PromptComplexityEstimator":
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        model = IlyaEstimator()
        missing, unexpected = model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")), strict=False)
        assert not missing, f"weights missing: {missing[:5]}"
        return tok, model, lambda s: [{"complexity": float(v)} for v in s.float().cpu()]
    model = AutoModelForSequenceClassification.from_pretrained(repo)
    if repo.startswith("Tamarillo/"):
        return tok, model, tamarillo
    if repo == "rohitMukhi/prompt_complexity_classifier":
        return tok, model, rohit
    if repo == "scombat/s1d1-router":
        return tok, model, s1d1
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    if repo.startswith("Horizon-Labs/"):                             # 17 sigmoid outputs, named
        return tok, model, lambda lg: [{n: float(v) for n, v in zip(names, row)} for row in torch.sigmoid(lg.float()).cpu().numpy()]
    return tok, model, softmax_fields([f"p_{n.lower()}" for n in names])


REPOS = ["Tamarillo/prompt-complexity-router-tiny-en", "Tamarillo/prompt-complexity-router-small",
         "Tamarillo/prompt-complexity-router-base", "rohitMukhi/prompt_complexity_classifier", "BCN001/llm-complexity-router",
         "scombat/s1d1-router", "Horizon-Labs/multilingual-prompt-task-complexity-small",
         "ilya-kolchinsky/PromptComplexityEstimator"]


def batches(lengths, budget):
    """Indices sorted by length, cut so that batch size x longest length <= budget tokens (bounded GPU memory)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


def score(repo: str) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, decode = load(repo)
    model.eval().to(dev)
    # DeBERTa-v3 overflows in fp16 (every output NaN): keep it in fp32 with a smaller token budget.
    deberta = isinstance(model, IlyaEstimator) or getattr(model.config, "model_type", "") == "deberta-v2"
    if deberta:
        model.float()                          # transformers 5.x loads the checkpoint's dtype, which may be fp16
    elif dev == "cuda":
        model.half()
    budget = 4096 if deberta else 8192
    qs = questions()
    texts = [t for _, t in qs]
    lengths = [len(x) for x in tok(texts, max_length=MAX_LEN, truncation=True)["input_ids"]]
    scored = {}
    with torch.inference_mode():
        for idx in batches(lengths, budget):
            enc = tok([texts[i] for i in idx], return_tensors="pt", max_length=MAX_LEN, padding=True, truncation=True)
            enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            out = model(**enc)
            logits = out if isinstance(out, torch.Tensor) else out.logits
            for i, d in zip(idx, decode(logits)):
                scored[i] = {k: round(v, 5) for k, v in d.items()}
    nan = sum(any(v != v for v in d.values()) for d in scored.values())
    if nan:
        raise RuntimeError(f"{nan} of {len(scored)} rows have NaN outputs; not written")
    write(repo.replace("/", "__"), [{"id": qs[i][0], **scored[i]} for i in range(len(qs))])
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    for r in (REPOS if sys.argv[1] == "all" else sys.argv[1:]):
        try:
            score(r)
        except Exception as e:                                     # one model's failure must not stop the others
            print(f"FAILED {r}: {type(e).__name__}: {e}", flush=True)
