"""Odvození sázkových trhů z matice pravděpodobností skóre."""
from __future__ import annotations

import numpy as np


def outcome_probs(mat: np.ndarray) -> np.ndarray:
    """[P(1), P(X), P(2)]."""
    return np.array([np.tril(mat, -1).sum(), np.trace(mat), np.triu(mat, 1).sum()])


def rescale_to_1x2(mat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Přeškáluje matici tak, aby P(1/X/2) odpovídalo cílovým pravděpodobnostem
    (rozložení skóre uvnitř každého výsledku zůstává z Dixon-Coles)."""
    cur = outcome_probs(mat)
    out = mat.copy()
    n = mat.shape[0]
    i, j = np.indices((n, n))
    for k, mask in enumerate((i > j, i == j, i < j)):
        if cur[k] > 0:
            out[mask] *= target[k] / cur[k]
    return out / out.sum()


def markets_from_matrix(mat: np.ndarray) -> dict[tuple[str, str], float]:
    n = mat.shape[0]
    i, j = np.indices((n, n))
    total = i + j
    p1, px, p2 = outcome_probs(mat)
    out = {
        ("1X2", "1"): p1, ("1X2", "X"): px, ("1X2", "2"): p2,
        ("DC", "1X"): p1 + px, ("DC", "12"): p1 + p2, ("DC", "X2"): px + p2,
    }
    for line in (1.5, 2.5, 3.5):
        over = float(mat[total > line].sum())
        out[(f"OU{line}", "Over")] = over
        out[(f"OU{line}", "Under")] = 1 - over
    btts = float(mat[(i >= 1) & (j >= 1)].sum())
    out[("BTTS", "Yes")] = btts
    out[("BTTS", "No")] = 1 - btts
    return {k: float(v) for k, v in out.items()}


def top_scores(mat: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    flat = np.argsort(mat, axis=None)[::-1][:k]
    n = mat.shape[1]
    return [(f"{f // n}:{f % n}", float(mat.flat[f])) for f in flat]


def expected_goals(mat: np.ndarray) -> tuple[float, float]:
    g = np.arange(mat.shape[0])
    return float((mat.sum(axis=1) * g).sum()), float((mat.sum(axis=0) * g).sum())
