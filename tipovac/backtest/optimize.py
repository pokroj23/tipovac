"""Celý backtest: ladění parametrů na tune sezóně, nezávislé vyhodnocení na testovacích sezónách."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import Config
from ..db import Database
from .metrics import (bootstrap_roi_ci, brier_binary, brier_multi, calibration_table, logloss_binary,
                      logloss_multi, market_probs_1x2, roi_summary, simulate_bets)
from .walkforward import evaluate_rows, run_walkforward

log = logging.getLogger(__name__)

P1X2 = ["1X2|1", "1X2|X", "1X2|2"]


@dataclass
class BacktestResult:
    competitions: list[str]
    tune_season: int
    test_seasons: list[int]
    best: dict[str, float]
    grid: pd.DataFrame
    metrics_1x2: pd.DataFrame
    metrics_ou25: pd.DataFrame
    calibration_1x2: pd.DataFrame
    calibration_ou25: pd.DataFrame
    bets: dict[str, pd.DataFrame]            # "closing" / "opening" → sázky na test sezónách
    roi: dict[str, pd.DataFrame] = field(default_factory=dict)
    roi_by_market: dict[str, pd.DataFrame] = field(default_factory=dict)
    roi_by_competition: dict[str, pd.DataFrame] = field(default_factory=dict)
    roi_ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    n_test_matches: int = 0
    predictions: pd.DataFrame | None = None
    roi_by_threshold: pd.DataFrame | None = None


def _onehot_outcomes(df: pd.DataFrame) -> np.ndarray:
    return df["outcome"].to_numpy(dtype=int)


def _odds_lookup(db: Database, keys: list[str]) -> dict[str, pd.DataFrame]:
    odds = db.odds_df(keys)
    return {k: g for k, g in odds.groupby("match_key")}


def _market_ou25(odds: pd.DataFrame, closing: bool) -> float | None:
    from ..betting.margin import fair_probs
    o = odds[(odds["market"] == "OU2.5") & (odds["bookmaker"] == "avg") & (odds["is_closing"].astype(bool) == closing)]
    s = o.set_index("selection")["price"]
    if "Over" not in s or "Under" not in s:
        return None
    return float(fair_probs([s["Over"], s["Under"]], "shin")[0])


def run_backtest(config: Config, db: Database, progress=None) -> BacktestResult:
    bt = config.section("backtest")
    comps = list(bt.get("competitions") or [])
    tune = int(bt["tune_season"])
    tests = [int(s) for s in bt["test_seasons"]]
    eval_seasons = [tune] + tests
    refit_days = int(bt.get("refit_days", 7))
    grid_cfg = bt.get("grid") or {}
    xis = list(grid_cfg.get("dc_xi") or [config.get("model.dc_xi")])
    ws = list(grid_cfg.get("ensemble_weight_dc") or [config.get("model.ensemble_weight_dc")])
    max_goals = int(config.get("model.max_goals", 6))

    matches = db.matches_df(comps, finished_only=True)
    matches = matches[matches["season"] <= max(eval_seasons)]
    if matches.empty or not matches["season"].isin(tests).any():
        raise RuntimeError("Pro backtest chybí data. Spusť nejdřív: python update_data.py --seasons "
                           f"{min(bt.get('warmup_seasons') or [tune]) }-{max(tests)}")
    team_country = {r["name"]: r["country"] for r in db.all_teams()}
    has_cups = any(config.competition(c).is_cup for c in comps)
    gammas = list(grid_cfg.get("gamma") or [config.get("league_strength.gamma")]) if has_cups \
        else [float(config.get("league_strength.gamma", 0.3))]

    grid_rows = []
    rows_by_xi = {}
    for i, xi in enumerate(xis):
        def prog(a, b, i=i):
            if progress:
                progress(f"ξ={xi} ({i + 1}/{len(xis)})", a, b)
        rows = run_walkforward(config, matches, team_country, eval_seasons, float(xi), refit_days, prog)
        rows_by_xi[xi] = rows
        tune_rows = [r for r in rows if r.season == tune]
        for w in ws:
            for g in gammas:
                df = evaluate_rows(tune_rows, float(w), float(g), max_goals)
                y = _onehot_outcomes(df)
                grid_rows.append({"dc_xi": xi, "ensemble_weight_dc": w, "gamma": g,
                                  "logloss_1x2": logloss_multi(df[P1X2].to_numpy(), y),
                                  "brier_1x2": brier_multi(df[P1X2].to_numpy(), y)})
    grid = pd.DataFrame(grid_rows).sort_values("logloss_1x2").reset_index(drop=True)
    best = grid.iloc[0][["dc_xi", "ensemble_weight_dc", "gamma"]].astype(float).to_dict()

    test_rows = [r for r in rows_by_xi[best["dc_xi"]] if r.season in tests]
    df = evaluate_rows(test_rows, best["ensemble_weight_dc"], best["gamma"], max_goals)
    odds_by_match = _odds_lookup(db, df["match_key"].tolist())

    # --- 1X2: model vs. složky vs. trh (na stejných zápasech) ---------------------
    y = _onehot_outcomes(df)
    mkt_close = [market_probs_1x2(odds_by_match[k], True) if k in odds_by_match else None for k in df["match_key"]]
    mkt_open = [market_probs_1x2(odds_by_match[k], False) if k in odds_by_match else None for k in df["match_key"]]
    have = np.array([a is not None and b is not None for a, b in zip(mkt_close, mkt_open)])
    sub, ys = df[have], y[have]
    variants = {
        "Model (ensemble)": sub[P1X2].to_numpy(),
        "Jen Dixon-Coles": sub[["p_dc_1", "p_dc_x", "p_dc_2"]].to_numpy(),
        "Jen Elo": sub[["p_elo_1", "p_elo_x", "p_elo_2"]].to_numpy(),
        "Trh – otevírací kurzy": np.array([p for p, h in zip(mkt_open, have) if h]),
        "Trh – uzavírací kurzy": np.array([p for p, h in zip(mkt_close, have) if h]),
        "Naivní (podíly výsledků)": np.tile(np.bincount(ys, minlength=3) / len(ys), (len(ys), 1)),
    }
    m1 = pd.DataFrame([{"model": k, "zápasů": len(ys), "brier": brier_multi(v, ys), "log_loss": logloss_multi(v, ys)}
                       for k, v in variants.items() if len(v) and not np.isnan(v).any()])

    # --- Over/Under 2.5 ---------------------------------------------------------
    y_ou = ((df["home_goals"] + df["away_goals"]) > 2.5).astype(int).to_numpy()
    ou_c = np.array([_market_ou25(odds_by_match[k], True) if k in odds_by_match else None for k in df["match_key"]],
                    dtype=object)
    ou_mask = np.array([v is not None for v in ou_c])
    ou_rows = []
    if ou_mask.any():
        yy = y_ou[ou_mask]
        for name, p in (("Model", df.loc[ou_mask, "OU2.5|Over"].to_numpy()),
                        ("Trh – uzavírací kurzy", ou_c[ou_mask].astype(float)),
                        ("Naivní", np.full(ou_mask.sum(), yy.mean()))):
            ou_rows.append({"model": name, "zápasů": int(ou_mask.sum()), "brier": brier_binary(p, yy),
                            "log_loss": logloss_binary(p, yy)})
    m_ou = pd.DataFrame(ou_rows)

    # --- kalibrace --------------------------------------------------------------
    p_flat = df[P1X2].to_numpy().ravel()
    y_flat = np.eye(3)[y].ravel()
    cal_1x2 = calibration_table(p_flat, y_flat, 10)
    cal_ou = calibration_table(df["OU2.5|Over"].to_numpy(), y_ou, 10)

    # --- ROI ------------------------------------------------------------------------
    tips_cfg = config.section("tips")
    stake = float(bt.get("stake", 1.0))
    bets, roi, roi_m, roi_c, ci = {}, {}, {}, {}, {}
    for label, closing in (("closing", True), ("opening", False)):
        b = simulate_bets(df, odds_by_match, tips_cfg, closing, stake)
        bets[label] = b
        roi[label] = roi_summary(b)
        roi_m[label] = roi_summary(b, "market")
        roi_c[label] = roi_summary(b, "competition")
        ci[label] = bootstrap_roi_ci(b)
    res = BacktestResult(comps, tune, tests, best, grid, m1, m_ou, cal_1x2, cal_ou, bets, roi, roi_m, roi_c, ci,
                         n_test_matches=len(df), predictions=df)
    res.roi_by_threshold = roi_by_threshold(bets.get("closing"), float(tips_cfg.get("min_value", 0.0)))
    return res


def roi_by_threshold(bets: pd.DataFrame | None, base: float,
                     thresholds=(0.0, 0.05, 0.10, 0.15, 0.20, 0.30)) -> pd.DataFrame:
    """Jak by vypadal ROI při přísnějším prahu value (jen prahy ≥ prahu, se kterým se sázelo)."""
    if bets is None or bets.empty:
        return pd.DataFrame()
    rows = []
    for thr in thresholds:
        if thr < base:
            continue
        b = bets[bets["value"] > thr]
        if b.empty:
            continue
        s = roi_summary(b).iloc[0]
        lo, hi = bootstrap_roi_ci(b)
        rows.append({"value >": f"{thr:.2f}", "sázek": int(s["bets"]), "úspěšnost": s["hit_rate"],
                     "průměrný kurz": s["avg_odds"], "roi": s["roi"], "95% CI": f"{lo:+.1%} až {hi:+.1%}"})
    return pd.DataFrame(rows)
