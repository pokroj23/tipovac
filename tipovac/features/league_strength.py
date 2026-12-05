"""Síla ligy z UEFA koeficientu země – posun útoku/obrany v pohárových zápasech."""
from __future__ import annotations

import math


def league_strength(country: str | None, cfg: dict) -> float:
    """s = ln(koeficient). Rozhoduje jen rozdíl s_home − s_away."""
    coefs = cfg.get("uefa_coefficients") or {}
    coef = coefs.get(country) if country else None
    if coef is None:
        coef = cfg.get("default_coefficient", 35.0)
    return math.log(max(float(coef), 1e-6))


def cup_log_rate_shift(country_home: str | None, country_away: str | None, cfg: dict,
                       gamma: float | None = None) -> float:
    """Posun log(λ_home) (a −posun log(λ_away)) pro pohárový zápas."""
    g = float(cfg.get("gamma", 0.3) if gamma is None else gamma)
    return g * (league_strength(country_home, cfg) - league_strength(country_away, cfg))
