"""Walk-forward backtest: model se přetrénuje každých N dní jen na datech před daným okamžikem."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from ..config import Config
from ..features.elo import EloSystem
from ..model.ensemble import MatchComponents, finalize
from ..model.predictor import Predictor
from ..timeutil import to_utc

log = logging.getLogger(__name__)


@dataclass
class BacktestRow:
    match_key: str
    competition: str
    season: int
    utc_date: pd.Timestamp
    home: str
    away: str
    home_goals: int
    away_goals: int
    trained_until: pd.Timestamp     # as_of použitého modelu (kontrola úniku dat)
    comp: MatchComponents


def run_walkforward(config: Config, matches: pd.DataFrame, team_country: dict[str, str | None],
                    test_seasons: list[int], xi: float, refit_days: int = 7,
                    progress=None) -> list[BacktestRow]:
    m = matches.dropna(subset=["home_goals"]).sort_values("utc_date", kind="stable").reset_index(drop=True)
    test_mask = m["season"].isin(test_seasons)
    if not test_mask.any():
        return []
    cups = {c.code for c in config.cups()}
    elo = EloSystem.from_config(config.section("elo"), team_country)
    predictor = Predictor(config, team_country, xi=xi)
    elo_rows: list[tuple] = []
    fed = 0  # počet zápasů již zpracovaných Elo systémem
    out: list[BacktestRow] = []

    start = to_utc(m.loc[test_mask, "utc_date"].min().normalize())
    end = m.loc[test_mask, "utc_date"].max()
    t = start
    last_outcome_fit_month = None
    n_windows = int((end - start).days // refit_days) + 1
    w_i = 0
    while t <= end:
        t_next = t + timedelta(days=refit_days)
        window = m[(m["utc_date"] >= t) & (m["utc_date"] < t_next) & test_mask]
        # 1) Elo: zpracovat všechny zápasy před t (pre-match ratingy = trénink modelu 1X2)
        while fed < len(m) and m.at[fed, "utc_date"] < t:
            r = m.iloc[fed]
            rh, ra = elo.update(r["home"], r["away"], int(r["home_goals"]), int(r["away_goals"]),
                                int(r["season"]), r["competition"] in cups)
            diff = rh + elo.home_advantage - ra
            outcome = 0 if r["home_goals"] > r["away_goals"] else 1 if r["home_goals"] == r["away_goals"] else 2
            elo_rows.append((r["match_key"], diff, outcome, r["utc_date"]))
            fed += 1
        if not window.empty:
            history = m.iloc[:fed]
            assert history.empty or history["utc_date"].max() < t, "Únik dat: trénink obsahuje budoucí zápasy"
            month = (t.year, t.month)
            refit_outcome = month != last_outcome_fit_month
            elo_train = pd.DataFrame(elo_rows, columns=["match_key", "elo_diff", "outcome", "utc_date"]) \
                if refit_outcome else None
            predictor.fit(history, t, elo=elo, elo_train=elo_train, refit_outcome_model=refit_outcome)
            last_outcome_fit_month = month
            for r in window.itertuples(index=False):
                comp = predictor.components(r.competition, r.home, r.away)
                out.append(BacktestRow(r.match_key, r.competition, int(r.season), r.utc_date, r.home, r.away,
                                       int(r.home_goals), int(r.away_goals), t, comp))
        w_i += 1
        if progress:
            progress(w_i, n_windows)
        t = t_next
    return out


def outcome_index(hg: int, ag: int) -> int:
    return 0 if hg > ag else 1 if hg == ag else 2


def evaluate_rows(rows: list[BacktestRow], w_dc: float, gamma: float, max_goals: int = 6) -> pd.DataFrame:
    """Finální pravděpodobnosti pro dané váhy (bez nového fitování)."""
    recs = []
    for r in rows:
        pred = finalize(r.comp, w_dc, gamma, max_goals)
        mk = pred.markets
        rec = {"match_key": r.match_key, "competition": r.competition, "season": r.season,
               "utc_date": r.utc_date, "home": r.home, "away": r.away,
               "home_goals": r.home_goals, "away_goals": r.away_goals,
               "outcome": outcome_index(r.home_goals, r.away_goals), "dc_used": r.comp.dc_used,
               "p_elo_1": r.comp.p_elo[0], "p_elo_x": r.comp.p_elo[1], "p_elo_2": r.comp.p_elo[2]}
        if pred.p_dc is not None:
            rec.update({"p_dc_1": pred.p_dc[0], "p_dc_x": pred.p_dc[1], "p_dc_2": pred.p_dc[2]})
        for (market, sel), p in mk.items():
            rec[f"{market}|{sel}"] = p
        recs.append(rec)
    df = pd.DataFrame(recs)
    if not df.empty and "p_dc_1" not in df:
        df[["p_dc_1", "p_dc_x", "p_dc_2"]] = np.nan
    return df
