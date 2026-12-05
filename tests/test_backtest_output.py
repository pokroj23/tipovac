"""Testy backtestu (walk-forward bez úniku dat, metriky) a výstupu (predikce, CSV, HTML)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from tests.conftest import synthetic_league
from tipovac.app import run_predictions
from tipovac.backtest.metrics import (bootstrap_roi_ci, brier_binary, brier_multi, calibration_table, logloss_binary,
                                      logloss_multi, roi_summary, settle, simulate_bets)
from tipovac.backtest.optimize import run_backtest
from tipovac.backtest.report import calibration_svg, write_report
from tipovac.backtest.walkforward import evaluate_rows, run_walkforward
from tipovac.db import Database
from tipovac.output.export import predictions_frame, tips_frame, write_csv, write_html
from tipovac.providers.base import Provider
from tipovac.providers.registry import ProviderRegistry
from tipovac.records import FINISHED, SCHEDULED, MatchRecord, OddsQuote
from tipovac.teams import TeamResolver


# --- metriky ---------------------------------------------------------------------
def test_brier_and_logloss():
    p = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    assert brier_multi(p, [0, 1]) == 0
    assert brier_multi(np.full((1, 3), 1 / 3), [0]) == pytest.approx(2 / 3)
    assert logloss_multi(np.full((2, 3), 1 / 3), [0, 2]) == pytest.approx(np.log(3))
    assert brier_binary([0.5], [1]) == 0.25
    assert logloss_binary([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))


def test_calibration_table():
    p = np.array([0.05, 0.08, 0.55, 0.52, 0.95])
    y = np.array([0, 0, 1, 0, 1])
    t = calibration_table(p, y, 10)
    assert t["n"].sum() == 5
    row = t[t["bin"] == "0.5–0.6"].iloc[0]
    assert row["observed"] == 0.5 and row["n"] == 2


@pytest.mark.parametrize("market,sel,hg,ag,exp", [
    ("1X2", "1", 2, 1, True), ("1X2", "X", 1, 1, True), ("1X2", "2", 1, 1, False),
    ("DC", "1X", 1, 1, True), ("DC", "12", 0, 0, False), ("DC", "X2", 0, 3, True),
    ("OU2.5", "Over", 2, 1, True), ("OU2.5", "Under", 2, 0, True), ("OU1.5", "Over", 1, 0, False),
    ("OU3.5", "Under", 2, 2, False), ("BTTS", "Yes", 1, 1, True), ("BTTS", "No", 3, 0, True),
])
def test_settle(market, sel, hg, ag, exp):
    assert settle(market, sel, hg, ag) is exp


def test_simulate_bets_and_roi():
    preds = pd.DataFrame([{"match_key": "a", "competition": "PL", "season": 2024,
                           "utc_date": pd.Timestamp("2024-09-01", tz="UTC"), "home": "H", "away": "A",
                           "home_goals": 2, "away_goals": 0, "1X2|1": 0.6, "1X2|X": 0.2, "1X2|2": 0.2},
                          {"match_key": "b", "competition": "PL", "season": 2024,
                           "utc_date": pd.Timestamp("2024-09-02", tz="UTC"), "home": "H", "away": "A",
                           "home_goals": 0, "away_goals": 1, "1X2|1": 0.6, "1X2|X": 0.2, "1X2|2": 0.2}])
    odds = pd.DataFrame([(m, "1X2", s, "avg", 1, p) for m in ("a", "b") for s, p in (("1", 2.0), ("X", 3.5),
                                                                                       ("2", 4.0))],
                        columns=["match_key", "market", "selection", "bookmaker", "is_closing", "price"])
    by = {k: g for k, g in odds.groupby("match_key")}
    bets = simulate_bets(preds, by, {"min_odds": 1.5, "min_value": 0, "markets": ["1X2"]}, closing=True)
    assert len(bets) == 2 and bets["selection"].tolist() == ["1", "1"]
    s = roi_summary(bets).iloc[0]
    assert s["profit"] == pytest.approx(0.0) and s["roi"] == pytest.approx(0.0)
    assert s["max_drawdown"] == pytest.approx(0.0) or s["max_drawdown"] >= 0
    assert simulate_bets(preds, by, {"min_odds": 1.5, "markets": ["1X2"]}, closing=False).empty
    lo, hi = bootstrap_roi_ci(pd.DataFrame({"profit": [1.0, -1.0] * 20}))
    assert lo < 0 < hi


# --- walk-forward --------------------------------------------------------------------
def two_seasons():
    a = synthetic_league(8, 2, seed=11, start=datetime(2022, 8, 1, 15, tzinfo=timezone.utc))
    a["season"] = 2022
    b = synthetic_league(8, 2, seed=12, start=datetime(2023, 8, 1, 15, tzinfo=timezone.utc))
    b["season"] = 2023
    b["match_key"] = [f"n{i}" for i in range(len(b))]
    return pd.concat([a, b], ignore_index=True)


def test_walkforward_has_no_lookahead(config):
    df = two_seasons()
    cfg = config.with_overrides({"model.dc_min_matches": 30})
    rows = run_walkforward(cfg, df, {}, [2023], xi=0.002, refit_days=7)
    assert len(rows) == (df["season"] == 2023).sum()
    for r in rows:
        assert r.trained_until <= r.utc_date            # model natrénovaný jen do začátku týdne
        assert r.utc_date - r.trained_until < timedelta(days=7)
    assert all(r.season == 2023 for r in rows)
    ev = evaluate_rows(rows, 0.6, 0.3)
    assert np.allclose(ev[["1X2|1", "1X2|X", "1X2|2"]].sum(axis=1), 1)


def test_walkforward_unaffected_by_future_data(config):
    """Predikce prvního testovacího týdne se nezmění, když do dat přidáme / změníme budoucí výsledky."""
    df = two_seasons()
    cfg = config.with_overrides({"model.dc_min_matches": 30})
    first = df[df["season"] == 2023]["utc_date"].min()
    week = first + timedelta(days=6)
    rows_a = run_walkforward(cfg, df, {}, [2023], 0.002, 7)
    tampered = df.copy()
    future = tampered["utc_date"] > week + timedelta(days=1)
    tampered.loc[future, "home_goals"] = 9
    rows_b = run_walkforward(cfg, tampered, {}, [2023], 0.002, 7)
    pa = [r.comp.p_elo for r in rows_a if r.utc_date < first + timedelta(days=7)]
    pb = [r.comp.p_elo for r in rows_b if r.utc_date < first + timedelta(days=7)]
    assert len(pa) > 0
    assert np.allclose(pa, pb)
    la = [r.comp.log_lam for r in rows_a if r.utc_date < first + timedelta(days=7)]
    lb = [r.comp.log_lam for r in rows_b if r.utc_date < first + timedelta(days=7)]
    assert np.allclose(la, lb)


def test_full_backtest_and_report(config, tmp_path):
    db = Database(":memory:")
    df = pd.concat([two_seasons().assign(season=s, utc_date=lambda d, s=s: d["utc_date"] + pd.DateOffset(years=s - 2022))
                    .assign(match_key=lambda d, s=s: [f"{s}-{i}" for i in range(len(d))])
                    for s in (2022, 2023, 2024)], ignore_index=True)
    df = df.drop_duplicates(["season", "home", "away", "utc_date"])
    teams = {t: db.add_team(t, t.lower(), "ENG") for t in set(df["home"]) | set(df["away"])}
    for r in df.itertuples():
        key = db.upsert_match(competition="PL", season=int(r.season), utc_date=r.utc_date.to_pydatetime(),
                              home_id=teams[r.home], away_id=teams[r.away], status=FINISHED,
                              home_goals=int(r.home_goals), away_goals=int(r.away_goals))
        db.upsert_odds(key, [OddsQuote("1X2", "1", 2.2, "avg", c) for c in (False, True)] +
                       [OddsQuote("1X2", "X", 3.4, "avg", c) for c in (False, True)] +
                       [OddsQuote("1X2", "2", 3.3, "avg", c) for c in (False, True)] +
                       [OddsQuote("OU2.5", s, 1.9, "avg", c) for s in ("Over", "Under") for c in (False, True)])
    db.commit()
    cfg = config.with_overrides({"backtest.competitions": ["PL"], "backtest.tune_season": 2023,
                                 "backtest.test_seasons": [2024], "backtest.warmup_seasons": [2022],
                                 "backtest.grid": {"dc_xi": [0.0, 0.002], "ensemble_weight_dc": [0.0, 1.0]},
                                 "model.dc_min_matches": 30})
    res = run_backtest(cfg, db)
    assert len(res.grid) == 4
    assert set(res.metrics_1x2["model"]) >= {"Model (ensemble)", "Trh – uzavírací kurzy", "Jen Elo"}
    assert res.n_test_matches > 0
    paths = write_report(res, tmp_path)
    html = paths["html"].read_text(encoding="utf-8")
    assert "Backtest modelu" in html and "<svg" in html and paths["png"].exists()
    svg = calibration_svg(res.calibration_1x2, "x")
    assert svg.startswith("<svg") and "<title>" in svg


# --- predikce + export --------------------------------------------------------------
class OfflineProvider(Provider):
    name = "offline"
    data_types = ("results", "fixtures", "odds")

    def __init__(self, config, history: pd.DataFrame, now: datetime):
        super().__init__(config)
        self.history, self.now = history, now

    def supports(self, data_type, comp, season):
        return comp.code == "PL"

    def get_results(self, comp, season):
        h = self.history[self.history["season"] == season]
        return [MatchRecord("PL", season, r.utc_date.to_pydatetime(), r.home, r.away, FINISHED,
                            int(r.home_goals), int(r.away_goals), "offline") for r in h.itertuples()]

    def get_fixtures(self, comp, date_from, date_to):
        when = self.now + timedelta(days=1)
        return [MatchRecord("PL", 2023, when, "Team00", "Team07", SCHEDULED, source="offline",
                            odds=[OddsQuote("1X2", "1", 2.5, "avg"), OddsQuote("1X2", "X", 3.4, "avg"),
                                  OddsQuote("1X2", "2", 3.0, "avg"), OddsQuote("OU2.5", "Over", 1.9, "avg"),
                                  OddsQuote("OU2.5", "Under", 1.9, "avg")])]


def test_run_predictions_and_exports(config, tmp_path):
    hist = synthetic_league(8, 4, seed=21)
    now = (hist["utc_date"].max() + pd.Timedelta(days=2)).to_pydatetime()
    cfg = config.with_overrides({"sources": {"results": ["offline"], "fixtures": ["offline"], "odds": []},
                                 "history_seasons": 0, "model.dc_min_matches": 30})
    db = Database(":memory:")
    reg = ProviderRegistry(cfg, db, providers={"offline": OfflineProvider(cfg, hist, now)})
    run = run_predictions(cfg, db, ["PL"], days=3, now=now, registry=reg)
    assert len(run.matches) == 1
    m = run.matches[0]
    assert m.has_odds and m.prediction.p_final.sum() == pytest.approx(1)
    assert m.prediction.p_final[0] > m.prediction.p_final[2]   # silný doma proti slabému
    assert run.tips, "Výhra favorita za 2.5 má mít kladnou value"
    assert all(t.odds >= 1.5 and t.value > 0 for t in run.tips)
    assert all(t.reasoning and "Forma" in t.reasoning for t in run.tips)
    pf, tf = predictions_frame(run, "Europe/Prague"), tips_frame(run, "Europe/Prague")
    assert {"p_1", "p_over_2_5", "p_btts", "skore_1"} <= set(pf.columns) and len(tf) == len(run.tips)
    p1, p2 = write_csv(run, tmp_path, "Europe/Prague")
    assert p1.exists() and p2.exists()
    page = write_html(run, tmp_path, "Europe/Prague", {"PL": "Premier League"}, cfg.section("tips")).read_text("utf-8")
    assert "Team00 – Team07" in page and "Premier League" in page
    # filtr minimálního kurzu
    cfg2 = cfg.with_overrides({"tips.min_odds": 5.0})
    run2 = run_predictions(cfg2, db, ["PL"], days=3, now=now, update=False, registry=reg)
    assert run2.tips == []
