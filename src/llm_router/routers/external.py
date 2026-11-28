"""Published, ready-made routers used as untuned baselines. Their per-prompt outputs are
precomputed by scripts/external_routers.py (data/external/*.jsonl) and looked up by prompt id.

- RouteLLMBertRouter: RouteLLM's released classifier (routellm/bert_gpt4_augmented, an
  XLM-RoBERTa-base model) gives P(strong model wins). Used as designed: a binary choice between a
  weak arm (fastest) and a strong arm (best average quality); sweeping the trade-off parameter is
  the same as sweeping RouteLLM's threshold. Nothing is fitted on our labels except which arms
  play "weak" and "strong".
- Arch-Router (katanemo/Arch-Router-1.5B): a 1.5B LLM that picks a route from natural-language
  descriptions. Routes = our 8 use-case descriptions; its pick feeds the same best-model-per-topic
  table as the other topic routers (TopicRouter kind='external').
"""
from __future__ import annotations

import numpy as np

from ..io_utils import read_jsonl
from .base import QualityRouter, RouterData, nan_col_mean
from .tokens import TokenModel


_ALIASES = {"strong_win": ("strong_win", "score"), "route": ("route",)}


def load_scores(path, key: str) -> dict:
    """{prompt id: value}. Accepts both row formats written by the two runner versions
    ({prompt_id, strong_win|route} and {id, score|route})."""
    out = {}
    for r in read_jsonl(path):
        pid = r.get("prompt_id", r.get("id"))
        val = next((r[k] for k in _ALIASES.get(key, (key,)) if k in r), None)
        if pid is not None and val is not None:
            out[pid] = val
    return out


class RouteLLMBertRouter(QualityRouter):
    def __init__(self, scores: dict[str, float]):
        super().__init__(TokenModel("mean"))
        self.scores = scores
        self.name = "routellm_bert"

    def _fit_target(self, data: RouterData, Y):
        q = nan_col_mean(Y)
        lat = np.nanmean(data.L, axis=0) if data.L is not None else np.arange(len(q), dtype=float)
        self.weak_ = int(np.argmin(lat))
        self.strong_ = int(np.argmax(q))
        if self.strong_ == self.weak_:
            self.strong_ = int(np.argsort(-q)[1])
        self.default_ = float(np.median([v for v in self.scores.values()])) if self.scores else 0.5

    def _predict_target(self, data: RouterData):
        p = np.array([self.scores.get(str(i), self.default_) for i in data.ids], dtype=float)
        q = np.full((len(data), len(self.arm_ids)), -1.0)  # other arms are never chosen
        q[:, self.strong_] = p
        q[:, self.weak_] = 1 - p
        return q, None

    def predict(self, data):
        pred = super().predict(data)
        # keep the "never chosen" arms strictly below any feasible utility after clipping
        pred.q = np.where(np.isin(np.arange(pred.q.shape[1]), [self.weak_, self.strong_])[None, :], pred.q, -1.0)
        return pred
