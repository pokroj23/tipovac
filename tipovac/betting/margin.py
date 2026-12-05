"""Odstranění marže sázkové kanceláře z kurzů jednoho trhu."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def overround(odds) -> float:
    return float(np.sum(1.0 / np.asarray(odds, dtype=float)) - 1.0)


def proportional(odds) -> np.ndarray:
    q = 1.0 / np.asarray(odds, dtype=float)
    return q / q.sum()


def shin(odds) -> np.ndarray:
    """Shinova metoda – marže se přiřazuje víc outsiderům (favourite-longshot bias)."""
    q = 1.0 / np.asarray(odds, dtype=float)
    s = q.sum()
    if s <= 1.0:
        return q / s

    def probs(z):
        return (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / s) - z) / (2 * (1 - z))

    try:
        z = brentq(lambda z: probs(z).sum() - 1.0, 0.0, 0.5)
    except ValueError:
        return q / s
    p = probs(z)
    return p / p.sum()


def fair_probs(odds, method: str = "shin") -> np.ndarray:
    if method == "proportional":
        return proportional(odds)
    if method == "shin":
        return shin(odds)
    raise ValueError(f"Neznámá metoda odstranění marže: {method}")
