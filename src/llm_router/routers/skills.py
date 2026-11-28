"""Skill-profile routing: describe a question by the *kinds of requirement* it makes, then predict
each model's success from that profile.

Offline, a large model (gpt-oss-20b) broke each labelled question into 1-5 requirements typed from
a fixed taxonomy (llm_router.facets.REQUIREMENT_TYPES: arithmetic, grounding, code, tool_call, ...).
The router never runs that large model at inference time. Instead:

  1. Skill predictor: question embedding -> P(requirement type present) for each of the 12 types
     (one logistic regression per type) and the expected number of requirements (ridge).
     Fitted on the TRAIN questions' decompositions only.
  2. Quality model: per model, a soft-label logistic regression on
     [predicted skill probabilities, predicted #requirements, trained-topic probabilities].

So the representation is "what abilities does this question demand", learned from the models'
point of view of a task, not merely "what is it about". Leakage rule: validation/test questions
are described only by *predicted* skills, never by their own decompositions.

To keep training features honest, the skill and topic probabilities used to fit the quality model
on training questions are out-of-fold (5-fold cross-fitting): the quality model learns from the
same kind of noisy, predicted profile it will see at run time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .base import QualityRouter, RouterData
from .baselines import TopicModel, _predict_soft, _soft_logistic
from .tokens import TokenModel

try:
    from ..facets import REQUIREMENT_TYPES
    SKILL_TYPES = list(REQUIREMENT_TYPES)
except Exception:  # facets module absent (e.g. trimmed demo install)
    SKILL_TYPES = ["factual_recall", "grounding", "arithmetic", "reasoning", "code", "tool_call", "extraction",
                   "classification", "summary_coverage", "format_constraint", "style_edit", "other"]


def load_decomp(path: str | Path) -> dict[str, tuple[np.ndarray, float]]:
    """prompt_id -> (12-dim 0/1 vector of requirement types present, number of requirements)."""
    out = {}
    idx = {t: i for i, t in enumerate(SKILL_TYPES)}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            reqs = r.get("requirements") or []
            v = np.zeros(len(SKILL_TYPES), dtype=np.float32)
            for q in reqs:
                v[idx.get(q.get("type"), idx["other"])] = 1.0
            n = float(r.get("n_requirements") or len(reqs) or 0)
            if n > 0:
                out[r["prompt_id"]] = (v, n)
    return out


class _SkillPredictor:
    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, emb: np.ndarray, S: np.ndarray, n: np.ndarray) -> "_SkillPredictor":
        self.models_ = []
        for j in range(S.shape[1]):
            y = S[:, j]
            pos = y.sum()
            if pos < 5 or pos > len(y) - 5:
                self.models_.append(float(y.mean()) if len(y) else 0.0)
            else:
                self.models_.append(LogisticRegression(C=self.C, max_iter=2000).fit(emb, y))
        self.nreg_ = Ridge(alpha=1.0).fit(emb, n)
        return self

    def predict(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P = np.column_stack([np.full(len(emb), m) if isinstance(m, float) else m.predict_proba(emb)[:, 1]
                             for m in self.models_])
        return P, np.clip(self.nreg_.predict(emb), 1.0, 5.0)


class SkillProfileRouter(QualityRouter):
    def __init__(self, decomp: dict, C: float = 1.0, C_skill: float = 1.0, use_topic: bool = True,
                 folds: int = 5, seed: int = 0, ood_guard: bool = True):
        super().__init__(TokenModel("knn"))
        self.decomp, self.C, self.C_skill, self.use_topic, self.folds, self.seed = decomp, C, C_skill, use_topic, folds, seed
        self.ood_guard = ood_guard
        self.name = f"skill_profile[C={C},topic={use_topic}]"

    # -- features --------------------------------------------------------------------------
    def _features(self, P: np.ndarray, n: np.ndarray, T: np.ndarray | None) -> np.ndarray:
        parts = [P, n[:, None]]
        if self.use_topic and T is not None:
            parts.append(T)
        return np.hstack(parts)

    def _skill_targets(self, data: RouterData):
        have = np.array([i in self.decomp for i in data.ids])
        S = np.stack([self.decomp[i][0] if h else np.zeros(len(SKILL_TYPES), np.float32) for i, h in zip(data.ids, have)])
        n = np.array([self.decomp[i][1] if h else 0.0 for i, h in zip(data.ids, have)])
        return have, S, n

    def _fit_target(self, data, Y):
        have, S, nreq = self._skill_targets(data)
        if have.sum() < 50:
            raise ValueError(f"skill_profile: only {int(have.sum())} training questions have decompositions")
        emb = data.emb
        # Final predictors (used at inference time) on all training questions with a decomposition.
        self.skill_ = _SkillPredictor(self.C_skill).fit(emb[have], S[have], nreq[have])
        self.topic_ = TopicModel("trained").fit(data) if self.use_topic else None
        # Out-of-fold predicted profiles for the training questions themselves.
        P_oof, n_oof = self.skill_.predict(emb)
        T_oof = self.topic_.proba(data) if self.use_topic else None
        kf = KFold(n_splits=self.folds, shuffle=True, random_state=self.seed)
        idx_have = np.flatnonzero(have)
        for tr, va in kf.split(np.arange(len(data))):
            tr_h = np.intersect1d(tr, idx_have)
            if len(tr_h) >= 50:
                sp = _SkillPredictor(self.C_skill).fit(emb[tr_h], S[tr_h], nreq[tr_h])
                P_oof[va], n_oof[va] = sp.predict(emb[va])
            if self.use_topic:
                tm = TopicModel("trained").fit(data.subset(tr))
                Pt = tm.proba(data.subset(va))
                # align class order with the final topic model
                cols = [tm.classes_.index(c) if c in tm.classes_ else None for c in self.topic_.classes_]
                T_oof[va] = np.column_stack([Pt[:, c] if c is not None else np.zeros(len(va)) for c in cols])
        F = self._features(P_oof, n_oof, T_oof)
        self.scaler_ = StandardScaler().fit(F)
        Fs = self.scaler_.transform(F)
        self.arm_models_ = [_soft_logistic(Fs, Y[:, a], self.C) for a in range(Y.shape[1])]
        # Empirical skill x arm success (for the slide / diagnostics): mean quality on training
        # questions whose decomposition contains the skill.
        self.skill_table_ = {}
        for j, t in enumerate(SKILL_TYPES):
            m = have & (S[:, j] > 0)
            if m.sum() >= 10:
                self.skill_table_[t] = {"n": int(m.sum()),
                                        **{a: float(np.nanmean(Y[m, k])) for k, a in enumerate(data.arm_ids)}}

    def _predict_target(self, data):
        P, n = self.skill_.predict(data.emb)
        T = self.topic_.proba(data) if self.use_topic else None
        Fs = self.scaler_.transform(self._features(P, n, T))
        return np.column_stack([_predict_soft(m, Fs) for m in self.arm_models_]), None

    def coefficient_table(self) -> dict:
        """Per arm: standardised logistic coefficient of each predicted skill (higher = the arm does
        better on questions demanding that skill, holding the topic fixed)."""
        names = SKILL_TYPES + ["n_requirements"]
        out = {}
        for a, m in zip(self.arm_ids, self.arm_models_):
            if isinstance(m, float):
                continue
            out[a] = {nm: float(c) for nm, c in zip(names, m.coef_[0][: len(names)])}
        return out
