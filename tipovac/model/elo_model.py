"""Elo rozdíl → P(1, X, 2) pomocí ordinální logistické regrese.

P(2)       = σ(θ1 − β·d)
P(X nebo 2) = σ(θ2 − β·d),  θ2 > θ1
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass
class EloOutcomeModel:
    beta: float = np.log(10) / 400
    theta1: float = -0.94
    theta2: float = 0.20
    n_fit: int = 0

    def probs(self, diff) -> np.ndarray:
        d = np.asarray(diff, dtype=float)
        p_away = expit(self.theta1 - self.beta * d)
        p_away_draw = expit(self.theta2 - self.beta * d)
        p = np.stack([1 - p_away_draw, p_away_draw - p_away, p_away], axis=-1)
        p = np.clip(p, 1e-6, 1)
        return p / p.sum(axis=-1, keepdims=True)

    def fit(self, diffs, outcomes, weights=None, min_matches: int = 200) -> "EloOutcomeModel":
        d = np.asarray(diffs, dtype=float)
        o = np.asarray(outcomes, dtype=int)
        if len(d) < min_matches:
            return self
        w = np.ones_like(d) if weights is None else np.asarray(weights, dtype=float)

        def nll(p):
            b, t1, gap = p
            m = EloOutcomeModel(b, t1, t1 + abs(gap))
            pr = m.probs(d)
            return -np.sum(w * np.log(pr[np.arange(len(o)), o]))

        res = minimize(nll, [self.beta, self.theta1, self.theta2 - self.theta1], method="Nelder-Mead",
                       options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2000})
        b, t1, gap = res.x
        return EloOutcomeModel(float(b), float(t1), float(t1 + abs(gap)), n_fit=len(d))
