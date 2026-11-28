"""Offline simulation of confidence-based cascades (FrugalGPT / AutoMix family).

Arms are tried from cheapest to most expensive; the answer of arm j is accepted when its mean
token log-probability is at or above that arm's threshold. Thresholds are expressed as a
quantile level t of each arm's *training* confidence distribution, so a single sweep over t
traces the cascade's quality-latency curve. Latency is the sum over every arm that was tried.
"""
from __future__ import annotations

import numpy as np

from .curves import PolicySet, nan_to_zero


class CascadeModel:
    def __init__(self, order: list[int], levels=np.linspace(0, 1, 41)):
        self.order, self.levels = list(order), np.asarray(levels)

    def fit(self, conf_train: np.ndarray) -> "CascadeModel":
        # thresholds_[k, j] = quantile level k of arm order[j]'s training confidence
        self.thresholds_ = np.stack(
            [np.nanquantile(conf_train[:, a], self.levels) for a in self.order], axis=1)
        return self

    def simulate(self, Q: np.ndarray, L: np.ndarray, conf: np.ndarray, name: str = "cascade") -> PolicySet:
        Qz = nan_to_zero(Q)
        n = Q.shape[0]
        Qs, Ls, labels = [], [], []
        for k, lvl in enumerate(self.levels):
            q = np.zeros(n)
            lat = np.zeros(n)
            open_ = np.ones(n, dtype=bool)
            for j, a in enumerate(self.order):
                lat[open_] += L[open_, a]
                last = j == len(self.order) - 1
                accept = open_ & (last | (np.nan_to_num(conf[:, a], nan=-1e9) >= self.thresholds_[k, j]))
                q[accept] = Qz[accept, a]
                open_ &= ~accept
            Qs.append(q)
            Ls.append(lat)
            labels.append(f"t={lvl:.3f}")
        return PolicySet(name, np.stack(Qs), np.stack(Ls), labels)
