"""Metriky backtestu: Brier score, log-loss, kalibrace a ROI tipů."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..betting.margin import fair_probs
from ..betting.selection import select_tips

EPS = 1e-12


def brier_multi(p: np.ndarray, outcome: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    onehot = np.eye(p.shape[1])[np.asarray(outcome, dtype=int)]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def logloss_multi(p: np.ndarray, outcome: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1)
    return float(-np.mean(np.log(p[np.arange(len(p)), np.asarray(outcome, dtype=int)])))


def brier_binary(p, y) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def logloss_binary(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """p a y jsou ploché vektory (předpověď, 0/1 výsledek)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = idx == b
        if mask.sum() == 0:
            continue
        rows.append({"bin": f"{edges[b]:.1f}–{edges[b + 1]:.1f}", "n": int(mask.sum()),
                     "predicted": float(p[mask].mean()), "observed": float(y[mask].mean())})
    return pd.DataFrame(rows)


def settle(market: str, selection: str, hg: int, ag: int) -> bool:
    if market == "1X2":
        return {"1": hg > ag, "X": hg == ag, "2": hg < ag}[selection]
    if market == "DC":
        return {"1X": hg >= ag, "12": hg != ag, "X2": hg <= ag}[selection]
    if market.startswith("OU"):
        line = float(market[2:])
        return (hg + ag > line) if selection == "Over" else (hg + ag < line)
    if market == "BTTS":
        both = hg > 0 and ag > 0
        return both if selection == "Yes" else not both
    raise ValueError(market)


def market_probs_1x2(odds: pd.DataFrame, closing: bool, method: str = "shin") -> np.ndarray | None:
    o = odds[(odds["market"] == "1X2") & (odds["bookmaker"] == "avg") & (odds["is_closing"].astype(bool) == closing)]
    s = o.set_index("selection")["price"]
    if not all(k in s.index for k in ("1", "X", "2")):
        return None
    return fair_probs([s["1"], s["X"], s["2"]], method)


def simulate_bets(preds: pd.DataFrame, odds_by_match: dict[str, pd.DataFrame], tips_cfg: dict,
                  closing: bool, stake: float = 1.0) -> pd.DataFrame:
    """Vsadí každý tip, který by aplikace doporučila (stejná pravidla jako v provozu)."""
    model_cols = [c for c in preds.columns if "|" in c]
    bets = []
    for rd in preds.to_dict("records"):  # (itertuples by přejmenoval sloupce typu "1X2|1")
        odds = odds_by_match.get(rd["match_key"])
        if odds is None or odds.empty:
            continue
        probs = {tuple(c.split("|")): rd[c] for c in model_cols}
        tips = select_tips(rd["match_key"], rd["competition"], rd["utc_date"], rd["home"], rd["away"], probs,
                           odds, tips_cfg, closing)
        hg, ag = int(rd["home_goals"]), int(rd["away_goals"])
        for t in tips:
            won = settle(t.market, t.selection, hg, ag)
            bets.append({"match_key": rd["match_key"], "competition": rd["competition"], "season": rd["season"],
                         "utc_date": rd["utc_date"], "home": rd["home"], "away": rd["away"],
                         "score": f"{hg}:{ag}", "market": t.market, "selection": t.selection,
                         "p_model": t.p_model, "p_market": t.p_market, "odds": t.odds, "value": t.value,
                         "won": won, "profit": stake * (t.odds - 1) if won else -stake})
    return pd.DataFrame(bets)


def roi_summary(bets: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame(columns=["bets", "hit_rate", "avg_odds", "profit", "roi", "max_drawdown"])

    def agg(b: pd.DataFrame) -> pd.Series:
        b = b.sort_values("utc_date")
        cum = b["profit"].cumsum()
        dd = float((cum.cummax() - cum).max()) if len(cum) else 0.0
        return pd.Series({"bets": len(b), "hit_rate": b["won"].mean(), "avg_odds": b["odds"].mean(),
                          "profit": b["profit"].sum(), "roi": b["profit"].sum() / len(b), "max_drawdown": dd})
    if by is None:
        return agg(bets).to_frame().T
    return bets.groupby(by).apply(agg, include_groups=False).reset_index()


def bootstrap_roi_ci(bets: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval spolehlivosti ROI (bootstrap přes sázky)."""
    if len(bets) < 10:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    prof = bets["profit"].to_numpy()
    samples = rng.choice(prof, size=(n, len(prof)), replace=True).mean(axis=1)
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))
