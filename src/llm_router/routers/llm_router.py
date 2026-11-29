"""LLM-as-router: a small local LLM reads the request and says which model to use (direct pick)
or how hard the request is (difficulty). The router LLM is asked once per prompt with
max_tokens=1 and top-20 logprobs (scripts/llm_router_label.py); its normalised letter / digit
distributions are looked up here by prompt id, as routers/external.py does for published routers.

Families (all share the default kNN answer-length model, so only the quality signal differs):
- LLMPickRawRouter      untuned: predicted quality of model m = P(router picks m).
- LLMPickCalRouter      per-model logistic regression of correctness on the five pick log-probs.
- LLMDifficultyRouter   per-model logistic regression on the difficulty distribution.
- TopicLLMDifficultyRouter  topic routing's table predictions + a per-model ridge on the
                        difficulty features, fitted to the topic residuals (cross-fitted topic).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..io_utils import read_jsonl
from .base import QualityRouter, RouterData, nan_col_mean
from .baselines import TopicModel, _predict_soft, _soft_logistic, topic_table
from .tokens import TokenModel

# Letters in order of CPU speed (fastest first). Facts from README.md and reports/: single-model
# accuracy and latency on the first locked test (reports/test/results.json), strengths from the
# requirement-level diagnostics (reports/facets/facets.md).
LETTERS = ["A", "B", "C", "D", "E"]
LETTER_ARM = {"A": "qwen3-0.6b", "B": "qwen2.5-coder-1.5b", "C": "qwen3-1.7b", "D": "qwen3-4b", "E": "granite-4.2-3b"}
DIGITS = ["1", "2", "3", "4", "5"]

PICK_SYSTEM = """You are a router. One of five small local models, running on a laptop CPU, will answer the user's request. Choose the fastest model that will still answer it correctly.

A: Qwen3-0.6B (0.6B parameters), about 5 s per answer, 40% correct overall. Fastest. It is the cheapest model that suffices on 57% of the questions some model answers correctly: simple facts, short classification and triage, easy extraction. Weak at maths, code and multi-step reasoning.
B: Qwen2.5-Coder-1.5B (1.5B), about 11 s per answer, 48% correct overall. Code specialist: short Python functions and code questions. Weaker at general knowledge and writing.
C: Qwen3-1.7B (1.7B), about 12 s per answer, 55% correct overall. Mid-size generalist; the best small model at factual recall; fair at summaries, rewriting and extraction.
D: Qwen3-4B (4B), about 29 s per answer, 69% correct overall. Strongest overall; best at tool and function calls, summaries, classification, extraction and style edits.
E: Granite-4.2-3B (3B), about 36 s per answer, 61% correct overall. Slowest. A different model family; best at arithmetic, word problems, reasoning, code and strict format constraints.

Reply with one letter only: A, B, C, D or E."""

DIFF_SYSTEM = """You rate requests. Rate how hard the user's request is for a small language model with 1-2 billion parameters to answer fully correctly.

1 = trivial, 2 = easy, 3 = moderate, 4 = hard, 5 = very hard (a 1-2B model would almost surely fail).

Reply with one digit only: 1, 2, 3, 4 or 5."""

MAX_CHARS = 6000

# Topic classifiers depend only on (training ids, C), not on the ridge settings, so the grid of
# TopicLLMDifficultyRouter configs shares them instead of refitting 6 classifiers per config.
_TOPIC_CACHE: dict = {}


def _cached_topic(data: RouterData, C: float) -> TopicModel:
    import hashlib

    key = (hashlib.sha1("\n".join(map(str, data.ids)).encode()).hexdigest(), C)
    if key not in _TOPIC_CACHE:
        if len(_TOPIC_CACHE) > 64:
            _TOPIC_CACHE.clear()
        _TOPIC_CACHE[key] = TopicModel("trained", C=C).fit(data)
    return _TOPIC_CACHE[key]


def truncate(text: str, max_chars: int = MAX_CHARS) -> str:
    """Keep the head and the tail (the actual ask often comes after a long document)."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.75)
    return text[:head] + "\n[... truncated ...]\n" + text[-(max_chars - head):]


def pick_user(text: str) -> str:
    return f"Request:\n<<<\n{truncate(text)}\n>>>\n\nWhich model (A, B, C, D or E)?"


def diff_user(text: str) -> str:
    return f"Request:\n<<<\n{truncate(text)}\n>>>\n\nDifficulty (1-5)?"


def load_llm_labels(path) -> dict:
    """{prompt id: record} from runs/llm_router/<router_model>.jsonl."""
    return {r["id"]: r for r in read_jsonl(path)}


def _dist(rec: dict | None, key: str, keys: list[str]) -> np.ndarray:
    if rec is None or key not in rec:
        return np.full(len(keys), 1.0 / len(keys))
    d = rec[key]
    p = np.array([float(d.get(k, 0.0)) for k in keys])
    s = p.sum()
    return p / s if s > 0 else np.full(len(keys), 1.0 / len(keys))


class _LLMLookup(QualityRouter):
    """Shared lookup: pick distribution over arms (in data.arm_ids order) and difficulty distribution."""

    def __init__(self, labels: dict, name: str):
        super().__init__(TokenModel("knn"))
        self.labels = labels
        self.name = name

    def _pick(self, data: RouterData) -> np.ndarray:
        """(n, A) P(router picks arm a), columns in data.arm_ids order."""
        col = {LETTER_ARM[l]: j for j, l in enumerate(LETTERS)}
        P = np.stack([_dist(self.labels.get(str(i)), "pick", LETTERS) for i in data.ids])
        return P[:, [col[a] for a in data.arm_ids]]

    def _diff(self, data: RouterData) -> np.ndarray:
        """(n, 7) difficulty features: the 5 probabilities, expected difficulty, mass captured."""
        rows = []
        for i in data.ids:
            r = self.labels.get(str(i))
            p = _dist(r, "diff", DIGITS)
            rows.append(np.r_[p, p @ np.arange(1, 6), (r or {}).get("diff_mass", 0.0)])
        return np.array(rows)

    def coverage(self, data: RouterData) -> float:
        return float(np.mean([str(i) in self.labels for i in data.ids]))


class LLMPickRawRouter(_LLMLookup):
    def __init__(self, labels: dict):
        super().__init__(labels, "llm_pick_raw")

    def _fit_target(self, data, Y):
        pass

    def _predict_target(self, data):
        return self._pick(data), None


class LLMPickCalRouter(_LLMLookup):
    def __init__(self, labels: dict, C: float = 1.0):
        super().__init__(labels, f"llm_pick_cal[C={C}]")
        self.C = C

    def _X(self, data):
        X = np.log(np.clip(self._pick(data), 1e-6, 1.0))
        return self.sc_.transform(X)

    def _fit_target(self, data, Y):
        self.sc_ = StandardScaler().fit(np.log(np.clip(self._pick(data), 1e-6, 1.0)))
        X = self._X(data)
        self.models_ = [_soft_logistic(X, Y[:, a], self.C) for a in range(Y.shape[1])]

    def _predict_target(self, data):
        X = self._X(data)
        return np.column_stack([_predict_soft(m, X) for m in self.models_]), None


class LLMDifficultyRouter(_LLMLookup):
    def __init__(self, labels: dict, C: float = 1.0):
        super().__init__(labels, f"llm_difficulty[C={C}]")
        self.C = C

    def _fit_target(self, data, Y):
        F = self._diff(data)
        self.sc_ = StandardScaler().fit(F)
        X = self.sc_.transform(F)
        self.models_ = [_soft_logistic(X, Y[:, a], self.C) for a in range(Y.shape[1])]

    def _predict_target(self, data):
        X = self.sc_.transform(self._diff(data))
        return np.column_stack([_predict_soft(m, X) for m in self.models_]), None


class TopicLLMDifficultyRouter(_LLMLookup):
    """Topic routing (trained topic classifier + smoothed per-topic table) plus a per-arm ridge on
    the difficulty features (optionally x topic probabilities), fitted to the residual
    Y - topic prediction. Residual targets are cross-fitted (5 folds: topic classifier and table
    fitted without the fold), so the ridge sees the same imperfect topic estimate it gets at test time."""

    def __init__(self, labels: dict, alpha: float = 10.0, smoothing: float = 5.0, C: float = 3.0, interactions: bool = False):
        super().__init__(labels, f"topic_llm_difficulty[a={alpha},s={smoothing},ix={int(interactions)}]")
        self.alpha, self.smoothing, self.C, self.interactions = alpha, smoothing, C, interactions

    def _feats(self, data, P):
        F = self.sc_.transform(self._diff(data))
        return np.hstack([F, P * F[:, 5:6]]) if self.interactions else F  # topic x expected difficulty

    def _topic_fit(self, data, Y):
        tm = _cached_topic(data, self.C)
        tab, _ = topic_table(data, Y, tm.classes_, self.smoothing)
        return tm, tab

    def _topic_pred(self, tm, tab, data, classes, fill):
        """(P over `classes`, table prediction); classes absent from the fold get the fill row."""
        P = np.zeros((len(data), len(classes)))
        T = np.tile(fill, (len(classes), 1))
        pk = tm.proba(data)
        for j, c in enumerate(tm.classes_):
            P[:, classes.index(c)] = pk[:, j]
            T[classes.index(c)] = tab[j]
        return P, P @ T

    def _fit_target(self, data, Y):
        self.topic_, self.table_ = self._topic_fit(data, Y)
        classes = self.topic_.classes_
        P = np.zeros((len(data), len(classes)))
        base = np.zeros(Y.shape, dtype=float)
        folds = np.arange(len(data)) % 5
        for k in range(5):
            tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            tm, tab = self._topic_fit(data.subset(tr), Y[tr])
            P[te], base[te] = self._topic_pred(tm, tab, data.subset(te), classes, nan_col_mean(Y[tr]))
        self.sc_ = StandardScaler().fit(self._diff(data))
        X = self._feats(data, P)
        self.ridges_ = []
        for a in range(Y.shape[1]):
            ok = np.isfinite(Y[:, a])
            self.ridges_.append(Ridge(alpha=self.alpha).fit(X[ok], Y[ok, a] - base[ok, a]))

    def _predict_target(self, data):
        P = self.topic_.proba(data)
        X = self._feats(data, P)
        return P @ self.table_ + np.column_stack([r.predict(X) for r in self.ridges_]), None


def llm_specs(labels: dict, tag: str = ""):
    """RouterSpecs for experiment.tune_family / run_comparison. `tag` suffixes the family name
    (one set of families per router model)."""
    from ..eval.experiment import RouterSpec

    sfx = f"@{tag}" if tag else ""
    Cs = (0.03, 0.3, 3.0)
    return [
        RouterSpec(f"llm_pick_raw{sfx}", False, [lambda: LLMPickRawRouter(labels)], note="router LLM's pick probabilities, untuned"),
        RouterSpec(f"llm_pick_cal{sfx}", False, [lambda c=c: LLMPickCalRouter(labels, C=c) for c in Cs],
                   note="per-model logistic on the five pick log-probabilities"),
        RouterSpec(f"llm_difficulty{sfx}", False, [lambda c=c: LLMDifficultyRouter(labels, C=c) for c in Cs],
                   note="per-model logistic on the difficulty distribution"),
        RouterSpec(f"topic_llm_difficulty{sfx}", False,
                   [lambda a=a, s=s, ix=ix: TopicLLMDifficultyRouter(labels, alpha=a, smoothing=s, interactions=ix)
                    for a in (3.0, 30.0, 300.0) for s in (5.0, 20.0) for ix in (False, True)],
                   note="topic table + per-model ridge on difficulty features fitted to topic residuals"),
    ]
