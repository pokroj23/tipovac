"""Dixon-Coles model (1997): bivariátní Poisson s korekcí nízkých skóre a časovým útlumem.

log λ (domácí) = c + h + att[home] + def[away]
log μ (hosté)  = c     + att[away] + def[home]
def > 0 = slabší obrana. Identifikace: Σ att = Σ def = 0 (penalizace) + L2 ridge.
Váha zápasu: exp(−ξ · stáří ve dnech).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from ..timeutil import to_utc

RHO_BOUNDS = (-0.25, 0.25)


@dataclass
class DCParams:
    teams: list[str]
    attack: np.ndarray
    defence: np.ndarray
    home: float
    intercept: float
    rho: float
    n_matches: int = 0
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.teams)}

    def has(self, team: str) -> bool:
        return team in self.index

    def team_params(self, team: str, unknown_attack: float = 0.0, unknown_defence: float = 0.0) -> tuple[float, float]:
        i = self.index.get(team)
        if i is None:
            return unknown_attack, unknown_defence
        return float(self.attack[i]), float(self.defence[i])

    def rates(self, home: str, away: str, neutral: bool = False, unknown_attack: float = -0.15,
              unknown_defence: float = 0.15) -> tuple[float, float]:
        ah, dh = self.team_params(home, unknown_attack, unknown_defence)
        aa, da = self.team_params(away, unknown_attack, unknown_defence)
        lam = np.exp(self.intercept + (0.0 if neutral else self.home) + ah + da)
        mu = np.exp(self.intercept + aa + dh)
        return float(lam), float(mu)


def tau(x: np.ndarray, y: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    t = np.ones_like(lam, dtype=float)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    t[m00] = 1 - lam[m00] * mu[m00] * rho
    t[m01] = 1 + lam[m01] * rho
    t[m10] = 1 + mu[m10] * rho
    t[m11] = 1 - rho
    return t


def time_weights(dates: pd.Series, as_of, xi: float) -> np.ndarray:
    age_days = (to_utc(as_of) - dates).dt.total_seconds().to_numpy() / 86400.0
    return np.exp(-xi * np.clip(age_days, 0, None))


def fit_dixon_coles(matches: pd.DataFrame, as_of, xi: float = 0.0019, ridge: float = 0.01,
                    init: DCParams | None = None, penalty: float = 100.0) -> DCParams:
    """Odhad parametrů metodou max. věrohodnosti. Používá jen zápasy s utc_date < as_of."""
    m = matches.dropna(subset=["home_goals"])
    m = m[m["utc_date"] < to_utc(as_of)]
    if m.empty:
        raise ValueError("Dixon-Coles: žádné zápasy k fitování")
    teams = sorted(set(m["home"]) | set(m["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = m["home"].map(idx).to_numpy()
    ai = m["away"].map(idx).to_numpy()
    x = m["home_goals"].to_numpy(dtype=int)
    y = m["away_goals"].to_numpy(dtype=int)
    w = time_weights(m["utc_date"], as_of, xi)
    w = w / w.mean()
    m00, m01, m10, m11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)

    def unpack(p):
        return p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1], p[2 * n + 2]

    def nll_grad(p):
        att, dfn, home, c, rho = unpack(p)
        log_lam = c + home + att[hi] + dfn[ai]
        log_mu = c + att[ai] + dfn[hi]
        lam, mu = np.exp(log_lam), np.exp(log_mu)
        t = np.ones_like(lam)
        t[m00] = 1 - lam[m00] * mu[m00] * rho
        t[m01] = 1 + lam[m01] * rho
        t[m10] = 1 + mu[m10] * rho
        t[m11] = 1 - rho
        t = np.maximum(t, 1e-10)
        ll = w * (np.log(t) + x * log_lam - lam + y * log_mu - mu)
        # gradienty podle log λ, log μ a ρ
        g_l = x - lam
        g_m = y - mu
        g_r = np.zeros_like(lam)
        g_l[m00] += -lam[m00] * mu[m00] * rho / t[m00]
        g_m[m00] += -lam[m00] * mu[m00] * rho / t[m00]
        g_r[m00] = -lam[m00] * mu[m00] / t[m00]
        g_l[m01] += lam[m01] * rho / t[m01]
        g_r[m01] = lam[m01] / t[m01]
        g_m[m10] += mu[m10] * rho / t[m10]
        g_r[m10] = mu[m10] / t[m10]
        g_r[m11] = -1 / t[m11]
        g_l *= w
        g_m *= w
        g_r *= w
        g_att = np.bincount(hi, g_l, n) + np.bincount(ai, g_m, n)
        g_def = np.bincount(ai, g_l, n) + np.bincount(hi, g_m, n)
        sa, sd = att.sum(), dfn.sum()
        obj = -ll.sum() + penalty * (sa ** 2 + sd ** 2) + ridge * (att @ att + dfn @ dfn)
        grad = np.concatenate([
            -g_att + 2 * penalty * sa + 2 * ridge * att,
            -g_def + 2 * penalty * sd + 2 * ridge * dfn,
            [-g_l.sum(), -(g_l.sum() + g_m.sum()), -g_r.sum()],
        ])
        return obj, grad

    p0 = np.zeros(2 * n + 3)
    p0[2 * n] = 0.25
    p0[2 * n + 1] = np.log(max((x.mean() + y.mean()) / 2, 0.1))
    p0[2 * n + 2] = -0.05
    if init is not None:
        for t, i in idx.items():
            if init.has(t):
                a, d = init.team_params(t)
                p0[i], p0[n + i] = a, d
        p0[2 * n], p0[2 * n + 1], p0[2 * n + 2] = init.home, init.intercept, init.rho
    bounds = [(-3, 3)] * (2 * n) + [(-1, 1), (-3, 3), RHO_BOUNDS]
    res = minimize(nll_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500})
    att, dfn, home, c, rho = unpack(res.x)
    return DCParams(teams, att.copy(), dfn.copy(), float(home), float(c), float(rho), n_matches=len(m))


def score_matrix(lam: float, mu: float, rho: float, max_goals: int = 6) -> np.ndarray:
    """Matice P(domácí = i, hosté = j) pro i, j ∈ 0..max_goals (normalizovaná na součet 1)."""
    g = np.arange(max_goals + 1)
    mat = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    mat[0, 0] *= 1 - lam * mu * rho
    mat[0, 1] *= 1 + lam * rho
    mat[1, 0] *= 1 + mu * rho
    mat[1, 1] *= 1 - rho
    mat = np.clip(mat, 0, None)
    return mat / mat.sum()
