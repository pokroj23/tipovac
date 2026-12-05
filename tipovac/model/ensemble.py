"""Kombinace Dixon-Coles a Elo modelu a výpočet finální predikce zápasu.

Postup:
1. DC dá λ, μ (u pohárů posunuté o γ·(s_home − s_away)) → matice skóre → P_dc(1X2)
2. Elo dá P_elo(1X2)
3. P = w·P_dc + (1−w)·P_elo
4. Absence změní λ, μ; poměr P_dc(s absencemi)/P_dc(bez) se promítne do P
5. Matice (s absencemi) se přeškáluje na finální P(1X2) → všechny trhy jsou konzistentní
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..features.absences import AbsenceEffect
from .dixon_coles import score_matrix
from .markets import expected_goals, markets_from_matrix, outcome_probs, rescale_to_1x2, top_scores


@dataclass
class MatchComponents:
    competition: str
    home: str
    away: str
    log_lam: float            # bez pohárového posunu a absencí
    log_mu: float
    rho: float
    strength_diff: float      # s_home − s_away (0 u ligových zápasů)
    p_elo: np.ndarray
    dc_used: bool
    elo_home: float
    elo_away: float
    elo_diff: float
    abs_home: AbsenceEffect = field(default_factory=AbsenceEffect)
    abs_away: AbsenceEffect = field(default_factory=AbsenceEffect)


@dataclass
class MatchPrediction:
    comp: MatchComponents
    lam: float
    mu: float
    p_dc: np.ndarray | None
    p_final: np.ndarray
    matrix: np.ndarray
    markets: dict[tuple[str, str], float]
    top_scores: list[tuple[str, float]]
    xg_home: float
    xg_away: float


def blend(p_dc: np.ndarray | None, p_elo: np.ndarray, w_dc: float) -> np.ndarray:
    if p_dc is None:
        return np.asarray(p_elo, dtype=float)
    p = w_dc * np.asarray(p_dc) + (1 - w_dc) * np.asarray(p_elo)
    return p / p.sum()


def finalize(c: MatchComponents, w_dc: float, gamma: float, max_goals: int = 6) -> MatchPrediction:
    shift = gamma * c.strength_diff
    lam = float(np.exp(c.log_lam + shift))
    mu = float(np.exp(c.log_mu - shift))
    mat_base = score_matrix(lam, mu, c.rho, max_goals)
    p_dc = outcome_probs(mat_base) if c.dc_used else None
    p = blend(p_dc, c.p_elo, w_dc)

    lam_a = lam * c.abs_home.attack_mult * c.abs_away.defence_mult
    mu_a = mu * c.abs_away.attack_mult * c.abs_home.defence_mult
    if (lam_a, mu_a) != (lam, mu):
        mat = score_matrix(lam_a, mu_a, c.rho, max_goals)
        ratio = outcome_probs(mat) / np.maximum(outcome_probs(mat_base), 1e-12)
        p = p * ratio
        p = p / p.sum()
    else:
        mat = mat_base
    mat = rescale_to_1x2(mat, p)
    xh, xa = expected_goals(mat)
    return MatchPrediction(c, lam_a, mu_a, p_dc, p, mat, markets_from_matrix(mat), top_scores(mat, 3), xh, xa)
