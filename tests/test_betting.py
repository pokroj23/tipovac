from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tipovac.betting.margin import fair_probs, overround, proportional, shin
from tipovac.betting.reasoning import build_context, explain
from tipovac.betting.selection import label_for, market_fair, select_tips
from tipovac.features.absences import AbsenceEffect
from tipovac.model.dixon_coles import score_matrix
from tipovac.model.markets import markets_from_matrix


def test_margin_removal_sums_to_one():
    odds = [1.80, 3.60, 4.50]
    assert overround(odds) > 0
    for method in ("proportional", "shin"):
        p = fair_probs(odds, method)
        assert p.sum() == pytest.approx(1)
        assert (p < 1 / np.array(odds) + 1e-12).all()  # férové p jsou nižší než implikované
    # Shin bere víc marže outsiderovi
    assert shin(odds)[2] < proportional(odds)[2]
    assert shin(odds)[0] > proportional(odds)[0]
    with pytest.raises(ValueError):
        fair_probs(odds, "xyz")


def test_no_margin_unchanged():
    p = shin([2.0, 2.0])
    assert p == pytest.approx([0.5, 0.5])


def odds_df(rows):
    return pd.DataFrame(rows, columns=["market", "selection", "bookmaker", "is_closing", "price"])


ODDS = odds_df([
    ("1X2", "1", "avg", 0, 2.10), ("1X2", "X", "avg", 0, 3.40), ("1X2", "2", "avg", 0, 3.60),
    ("1X2", "1", "max", 0, 2.25), ("1X2", "X", "max", 0, 3.60), ("1X2", "2", "max", 0, 3.90),
    ("OU2.5", "Over", "avg", 0, 1.40), ("OU2.5", "Under", "avg", 0, 2.90),
    ("DC", "1X", "avg", 0, 1.30), ("DC", "X2", "avg", 0, 1.75),
    ("BTTS", "Yes", "avg", 0, 1.65), ("BTTS", "No", "avg", 0, 2.15),
])
CFG = {"min_odds": 1.5, "min_value": 0.0, "max_odds": 10, "odds_choice": "avg", "margin_method": "shin",
       "markets": ["1X2", "DC", "OU1.5", "OU2.5", "OU3.5", "BTTS"]}


def test_select_tips_filters_and_sorts():
    probs = {("1X2", "1"): 0.55, ("1X2", "X"): 0.25, ("1X2", "2"): 0.20,
             ("OU2.5", "Over"): 0.75, ("OU2.5", "Under"): 0.25,
             ("DC", "1X"): 0.80, ("DC", "X2"): 0.45, ("BTTS", "Yes"): 0.50, ("BTTS", "No"): 0.50}
    tips = select_tips("k", "PL", pd.Timestamp("2026-12-05", tz="UTC"), "A", "B", probs, ODDS, CFG)
    sels = [(t.market, t.selection) for t in tips]
    assert ("1X2", "1") in sels           # 0.55*2.10-1 = 0.155
    assert ("OU2.5", "Over") not in sels  # kurz 1.40 < 1.5 i přes value
    assert ("DC", "1X") not in sels       # kurz 1.30 < 1.5
    assert ("DC", "X2") not in sels       # 0.45*1.75-1 < 0
    assert ("BTTS", "No") in sels         # 0.50*2.15-1 = 0.075 > 0
    assert ("BTTS", "Yes") not in sels    # 0.50*1.65-1 < 0
    assert all(t.odds >= 1.5 and t.value > 0 for t in tips)
    assert [t.value for t in tips] == sorted([t.value for t in tips], reverse=True)
    t1 = next(t for t in tips if t.selection == "1")
    assert t1.value == pytest.approx(0.55 * 2.10 - 1)
    assert t1.fair_odds == pytest.approx(1 / 0.55)
    assert 0.40 < t1.p_market < 1 / 2.10


def test_btts_value_included_when_positive():
    probs = {("BTTS", "Yes"): 0.65, ("BTTS", "No"): 0.35}
    tips = select_tips("k", "PL", None, "A", "B", probs, ODDS, CFG)
    assert [(t.market, t.selection) for t in tips] == [("BTTS", "Yes")]


def test_threshold_from_config_and_max_odds():
    probs = {("1X2", "1"): 0.55, ("1X2", "X"): 0.25, ("1X2", "2"): 0.20}
    assert select_tips("k", "PL", None, "A", "B", probs, ODDS, {**CFG, "min_value": 0.2}) == []
    assert select_tips("k", "PL", None, "A", "B", probs, ODDS, {**CFG, "min_odds": 2.5}) == []
    tips = select_tips("k", "PL", None, "A", "B", probs, ODDS, {**CFG, "odds_choice": "max"})
    assert tips[0].odds == 2.25 and tips[0].bookmaker == "max"


def test_dc_market_prob_from_1x2():
    probs = {("DC", "X2"): 0.60}
    tips = select_tips("k", "PL", None, "A", "B", probs, ODDS, CFG)
    assert tips and tips[0].p_market == pytest.approx(sum(market_fair(ODDS, "1X2", "shin")[s] for s in "X2"))


def test_closing_odds_selection():
    o = pd.concat([ODDS, odds_df([("1X2", "1", "avg", 1, 1.90)])])
    probs = {("1X2", "1"): 0.55}
    assert select_tips("k", "PL", None, "A", "B", probs, o, CFG, closing=True)[0].odds == 1.90


def test_labels():
    assert label_for("1X2", "1", "Sparta", "Slavia") == "Výhra Sparta"
    assert label_for("OU2.5", "Over", "a", "b") == "Více než 2,5 gólu"
    assert label_for("DC", "X2", "a", "Slavia").startswith("Slavia")


def test_reasoning_text():
    rows = [("2025-08-10", "A", "B", 2, 0), ("2025-08-17", "B", "A", 1, 1), ("2025-08-24", "A", "B", 3, 1)]
    df = pd.DataFrame(rows, columns=["utc_date", "home", "away", "home_goals", "away_goals"])
    df["utc_date"] = pd.to_datetime(df["utc_date"], utc=True)
    df["competition"], df["season"], df["match_key"] = "PL", 2025, ["a", "b", "c"]
    h = build_context(df, "A", "2025-09-01", 2025, "PL", 1600)
    a = build_context(df, "B", "2025-09-01", 2025, "PL", 1500)
    assert h.rank == 1 and h.form5.sequence == "WDW"
    txt = explain("1X2", h, a, 165, AbsenceEffect(), AbsenceEffect(), (1.8, 0.9))
    assert "Elo +165" in txt and "absence neznámé" in txt and "pořadí 1. vs 2." in txt
    txt2 = explain("OU2.5", h, a, 165, AbsenceEffect(0.9, 1.0, ["Kane"], 1, True), AbsenceEffect(known=True),
                   (1.8, 0.9))
    assert "góly doma" in txt2 and "Kane" in txt2 and "1,80:0,90" in txt2
