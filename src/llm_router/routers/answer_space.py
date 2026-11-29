"""Answer-space, density-aware router (reports/prereg_answer_space.md).

1. Answer space: a ridge map from question embedding to answer embedding, fitted on training
   questions that have an answer (dataset reference or a verified golden answer). Every question,
   training or new, is represented by its *predicted* answer embedding (cross-fitted for training
   rows), so a new question never needs an answer. The joint space concatenates the question
   embedding and aw x the predicted answer embedding: questions whose answers look alike move closer.
2. Density: how crowded a question's neighbourhood of training questions is, in the question space
   and the joint space (top-1 / top-5 / top-20 similarity, counts above fixed levels, similarity mass),
   and how much the neighbours' quality labels disagree per model. Training rows leave themselves out.
3. MLP: predicts each model's quality (target 'direct') or the residual over the cross-fitted topic
   estimate (target 'resid'), from [question emb, predicted answer emb, density, topic probs, hand].
4. Uncertainty: sigma_a(x)^2 = (m * var_nb_a + k0 * var_global_a) / (m + k0), with m the
   similarity mass of the neighbourhood. Sparse question -> small m -> sigma near the global spread,
   which is largest for weak models. Routing uses q - penalty * (sigma - mean_a sigma), a lower
   confidence bound with the per-prompt constant removed (it never changes a choice).
"""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.neural_network import MLPRegressor

from ..answer_space import AnswerStore
from .base import QualityRouter, RouterData, nan_col_mean
from .residual import _TopicBase
from .tokens import TokenModel

_FIT_CACHE: dict = {}
TAU = 0.05          # similarity temperature (cosine units) for neighbour weights
LEVELS = (0.8, 0.9)


def _unit(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


class AnswerMap:
    """Ridge: question embedding -> answer embedding (centred), with cross-fitted training predictions."""

    def __init__(self, alpha: float = 3.0, folds: int = 5):
        self.alpha, self.folds = alpha, folds

    @staticmethod
    def _solve(X, Y, alpha):
        mx, my = X.mean(0), Y.mean(0)
        Xc, Yc = X - mx, Y - my
        W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ Yc)
        return W, mx, my

    def fit(self, Eq, Ea, mask):
        self.W_, self.mx_, self.my_ = self._solve(Eq[mask], Ea[mask], self.alpha)
        oof = self.predict(Eq)                       # rows without an answer were not in the fit
        idx = np.flatnonzero(mask)
        f = np.random.default_rng(0).permutation(len(idx)) % self.folds
        for k in range(self.folds):
            tr, te = idx[f != k], idx[f == k]
            W, mx, my = self._solve(Eq[tr], Ea[tr], self.alpha)
            oof[te] = _unit((Eq[te] - mx) @ W + my)
        self.oof_ = oof
        return self

    def predict(self, Eq):
        return _unit((Eq - self.mx_) @ self.W_ + self.my_)


def neighbourhood(Zx, Zref, Yref, k: int = 20, exclude_self: bool = False):
    """Density features (n, 6), neighbour label variance (n, A), similarity mass (n,)."""
    S = Zx @ Zref.T
    if exclude_self:
        np.fill_diagonal(S, -np.inf)
    k = min(k, S.shape[1] - 1)
    part = np.argpartition(-S, k, axis=1)[:, :k]
    s = np.take_along_axis(S, part, axis=1)
    order = np.argsort(-s, axis=1)
    s, part = np.take_along_axis(s, order, axis=1), np.take_along_axis(part, order, axis=1)
    w = np.exp((s - 1.0) / TAU)                      # absolute: a sparse neighbourhood has little mass
    mass = w.sum(1)
    Yn = Yref[part]                                  # (n, k, A)
    wn = w / np.maximum(mass[:, None], 1e-12)
    mu = np.einsum("nk,nka->na", wn, Yn)
    var = np.einsum("nk,nka->na", wn, (Yn - mu[:, None, :]) ** 2)
    feats = np.column_stack([s[:, 0], s[:, :5].mean(1), s.mean(1)] +
                            [np.log1p((S >= t).sum(1)) for t in LEVELS] + [np.log(mass + 1e-6)])
    return feats, var, mass


class QADensityRouter(QualityRouter):
    def __init__(self, target: str = "resid", aw: float = 0.5, dens: bool = True, penalty: float = 0.5,
                 width: int = 256, alpha: float = 1.0, k_nb: int = 20, k0: float = 2.0, level: str = "use_case",
                 seed: int = 0, n_seeds: int = 3):
        super().__init__(TokenModel("knn"))
        self.target, self.aw, self.dens, self.penalty, self.width = target, aw, dens, penalty, width
        self.alpha, self.k_nb, self.k0, self.level, self.seed, self.n_seeds = alpha, k_nb, k0, level, seed, n_seeds
        self.name = f"qa_dens[t={target},aw={aw},d={int(dens)},pen={penalty},w={width}]"

    # ------------------------------------------------------------------ features
    def _spaces(self, Eq, Ahat):
        Zz = _unit(np.hstack([Eq, self.aw * Ahat])) if self.aw > 0 else Eq
        return Eq, Zz

    def _feats(self, Eq, Ahat, P, hand, train: bool):
        Zq, Zz = self._spaces(Eq, Ahat)
        Fq, var_q, mass_q = neighbourhood(Zq, self.ref_q_, self.ref_Y_, self.k_nb, exclude_self=train)
        if self.aw > 0:
            Fz, var_z, mass_z = neighbourhood(Zz, self.ref_z_, self.ref_Y_, self.k_nb, exclude_self=train)
        else:
            Fz, var_z, mass_z = None, var_q, mass_q
        blocks = [Eq]
        if self.aw > 0:
            blocks.append(self.aw * Ahat)
        if self.dens:
            D = np.hstack([Fq] + ([Fz] if Fz is not None else []) + [np.sqrt(var_z)])
            if train:
                self.dmu_, self.dsd_ = D.mean(0), D.std(0) + 1e-6
                start = sum(b.shape[1] for b in blocks)
                self.dslice_ = (start, start + D.shape[1])
            blocks.append((D - self.dmu_) / self.dsd_)
        blocks += [P, (hand - self.hmu_) / self.hsd_]
        return np.hstack(blocks), var_z, mass_z, Fq

    # ------------------------------------------------------------------ fit / predict
    def _key(self, data, Y):
        h = hashlib.sha1(np.asarray(data.ids).astype(str).tobytes())
        h.update(np.nan_to_num(Y, nan=-1).tobytes())
        return (h.hexdigest(), self.target, self.aw, self.dens, self.width, self.alpha, self.k_nb, self.k0,
                self.level, self.seed, self.n_seeds)

    def _fit_target(self, data: RouterData, Y: np.ndarray):
        key = self._key(data, Y)
        if key in _FIT_CACHE:                         # penalty does not change the fit: reuse it
            self.__dict__.update({k: v for k, v in _FIT_CACHE[key].items()})
            return
        Eq = data.emb_q if data.emb_q is not None else data.emb
        Ea, m = AnswerStore.lookup(data.ids)
        self.amap_ = AnswerMap().fit(Eq, Ea, m) if m.sum() >= 50 else None
        Ahat = self.amap_.oof_ if self.amap_ is not None else np.zeros_like(Eq)
        self.fill_ = nan_col_mean(Y)
        Yf = np.where(np.isfinite(Y), Y, self.fill_)
        self.ref_Y_ = Yf
        self.ref_q_, self.ref_z_ = self._spaces(Eq, Ahat)
        self.var_glob_ = Yf.var(0)
        self.base_ = _TopicBase(level=self.level).fit(data, Y)
        self.hmu_, self.hsd_ = data.hand.mean(0), data.hand.std(0) + 1e-6
        X, _, _, _ = self._feats(Eq, Ahat, self.base_.oof_P_, data.hand, train=True)
        if self.target == "resid":
            R = Y - self.base_.oof_b_
            R = R - np.nanmean(R, axis=1, keepdims=True)
            T = np.where(np.isfinite(R), R, 0.0)
        else:
            T = Yf
        # Average of a few seeds: a single MLP's routing curve moves by ~0.005 AUC between seeds.
        self.mlps_ = [MLPRegressor(hidden_layer_sizes=(self.width,), alpha=self.alpha, max_iter=300, early_stopping=True,
                                   validation_fraction=0.1, n_iter_no_change=15, random_state=self.seed + j).fit(X, T)
                      for j in range(self.n_seeds)]
        _FIT_CACHE[key] = {k: v for k, v in self.__dict__.items() if k.endswith("_") and k != "token_model"}

    def components(self, data: RouterData) -> dict:
        """Everything the decision uses, for diagnostics (density bins, partial dependence)."""
        Eq = data.emb_q if data.emb_q is not None else data.emb
        Ahat = self.amap_.predict(Eq) if self.amap_ is not None else np.zeros_like(Eq)
        P = self.base_.proba(data)
        X, var, mass, Fq = self._feats(Eq, Ahat, P, data.hand, train=False)
        out = self._mlp(X, len(data))
        q = P @ self.base_.table_ + out if self.target == "resid" else out
        sigma = np.sqrt((mass[:, None] * var + self.k0 * self.var_glob_[None, :]) / (mass[:, None] + self.k0))
        return {"q": q, "sigma": sigma, "mass": mass, "density_q": Fq, "X": X}

    def density_slice(self):
        """Columns of the feature matrix that hold the density block (None without density features)."""
        return slice(*self.dslice_) if self.dens and hasattr(self, "dslice_") else None

    def _mlp(self, X, n):
        return np.mean([np.atleast_2d(m.predict(X)).reshape(n, -1) for m in self.mlps_], axis=0)

    def _predict_target(self, data: RouterData):
        c = self.components(data)
        s = c["sigma"]
        return c["q"] - self.penalty * (s - s.mean(1, keepdims=True)), s

    def predict_from_X(self, X: np.ndarray, data: RouterData) -> np.ndarray:
        """Quality prediction from a (possibly edited) feature matrix: partial dependence."""
        out = self._mlp(X, len(data))
        return self.base_.proba(data) @ self.base_.table_ + out if self.target == "resid" else out


def answer_space_specs():
    from ..eval.experiment import RouterSpec

    specs = []
    for target in ("direct", "resid"):
        for aw in (0.0, 0.5, 1.0):
            for dens in (False, True):
                fam = f"qa_{target}_aw{aw:g}_{'dens' if dens else 'nodens'}"
                specs.append(RouterSpec(fam, False, [
                    (lambda t=target, a=aw, d=dens, p=p, w=w: QADensityRouter(target=t, aw=a, dens=d, penalty=p, width=w))
                    for p in (0.0, 0.5, 1.0) for w in (64, 256)],
                    note="answer-space + density MLP (prereg_answer_space.md)"))
    return specs
