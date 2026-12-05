from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tipovac.features.absences import absence_effect, player_impacts
from tipovac.features.elo import EloSystem, elo_to_goal_rates, expected_score, mov_multiplier
from tipovac.features.form import decay_weights, form, goal_stats, team_matches
from tipovac.features.league_strength import cup_log_rate_shift, league_strength
from tipovac.features.standings import league_table
from tipovac.features.strength import relative_strength
from tipovac.records import InjuryRecord, PlayerStat


def mk(rows):
    df = pd.DataFrame(rows, columns=["utc_date", "home", "away", "home_goals", "away_goals"])
    df["utc_date"] = pd.to_datetime(df["utc_date"], utc=True)
    df["competition"] = "PL"
    df["season"] = 2025
    df["match_key"] = [f"k{i}" for i in range(len(df))]
    return df


MATCHES = mk([
    ("2025-08-10", "A", "B", 2, 0),
    ("2025-08-17", "B", "C", 1, 1),
    ("2025-08-24", "C", "A", 0, 3),
    ("2025-08-31", "A", "C", 1, 2),
    ("2025-09-07", "B", "A", 0, 0),
])


def test_league_table():
    t = league_table(MATCHES, "PL", 2025)
    a = t[t["team"] == "A"].iloc[0]
    assert (a["played"], a["points"], a["gf"], a["ga"], a["rank"]) == (4, 7, 6, 2, 1)
    assert t["rank"].tolist() == [1, 2, 3]
    # bez úniku: tabulka k datu
    t2 = league_table(MATCHES, "PL", 2025, as_of="2025-08-20")
    assert t2[t2["team"] == "A"].iloc[0]["played"] == 1


def test_form_decay_and_no_leak():
    w = decay_weights(5, 0.85)
    assert w[0] == 1 and all(np.diff(w) < 0)
    f = form(MATCHES, "A", as_of="2025-09-08", n=5, decay=0.85)
    assert f.sequence == "DLWW"
    # novější zápasy mají vyšší váhu: remíza a prohra táhnou dolů víc než prosté průměrování
    assert f.ppg < (1 + 0 + 3 + 3) / 4
    f_early = form(MATCHES, "A", as_of="2025-08-25", n=5)
    assert f_early.sequence == "WW"
    assert form(MATCHES, "Z").n == 0


def test_goal_stats_home_away():
    g = goal_stats(MATCHES, "A", as_of="2025-12-31")
    assert (g.n_home, g.n_away) == (2, 2)
    assert g.home_gf == pytest.approx(1.5) and g.home_ga == pytest.approx(1.0)
    assert g.away_gf == pytest.approx(1.5) and g.away_ga == pytest.approx(0.0)
    assert g.gf == pytest.approx(1.5)


def test_team_matches_perspective():
    tm = team_matches(MATCHES, "C")
    newest = tm.iloc[0]  # 31. 8.: A – C 1:2
    assert (newest["venue"], newest["gf"], newest["ga"], newest["result"]) == ("A", 2, 1, "W")
    assert tm["result"].tolist() == ["W", "L", "D"]


def test_relative_strength_average_is_one():
    rs = relative_strength(MATCHES, "PL", 2025)
    a = rs[rs["team"] == "A"].iloc[0]
    assert a["attack"] > 1 and a["defence"] < 1


def test_elo_symmetry_and_home_advantage():
    elo = EloSystem(k=20, home_advantage=65)
    rh, ra = elo.update("A", "B", 1, 0, 2025)
    assert rh == ra == 1450
    assert elo.rating("A") - 1450 == pytest.approx(1450 - elo.rating("B"))
    # zisk za výhru doma je menší než za výhru venku
    e2 = EloSystem(k=20, home_advantage=65)
    e2.update("B", "A", 0, 1, 2025)
    assert e2.rating("A") - 1450 > elo.rating("A") - 1450
    assert mov_multiplier(1) == 1 and mov_multiplier(2) == 1.5 and mov_multiplier(4) == pytest.approx(15 / 8)
    assert expected_score(1500, 1500, 0) == pytest.approx(0.5)


def test_elo_process_prematch_and_regression():
    elo = EloSystem(k=20, home_advantage=65, season_regression=0.5, initial_by_country={"ENG": 1600},
                    team_country={"A": "ENG", "B": "ENG"})
    df = MATCHES.copy()
    out = elo.process(df)
    assert out.iloc[0]["elo_home"] == 1600  # první zápas = startovní rating
    assert len(out) == len(df)
    before = elo.rating("A")
    elo.update("A", "B", 0, 0, 2026)  # nová sezóna → regrese k průměru
    assert abs(elo.ratings["A"] - 1600) < abs(before - 1600) + 20


def test_elo_to_goal_rates_monotonic():
    l1, m1 = elo_to_goal_rates(300)
    l2, m2 = elo_to_goal_rates(-100)
    assert l1 > l2 and m1 < m2


ABS_CFG = {"enabled": True, "assist_weight": 0.7, "goal_share_weight": 0.7, "minutes_share_weight": 0.3,
           "attack_weight": 0.6, "defence_weight": 0.35, "questionable_factor": 0.5, "min_multiplier": 0.7,
           "max_defence_multiplier": 1.3, "key_player_threshold": 0.15}


def squad():
    s = [PlayerStat("T", "st", "Striker", "F", 1800, 15, 3), PlayerStat("T", "gk", "Keeper", "G", 1800, 0, 0),
         PlayerStat("T", "cb", "Defender", "D", 1700, 1, 0), PlayerStat("T", "mf", "Mid", "M", 1500, 2, 6)]
    s += [PlayerStat("T", f"p{i}", f"P{i}", "M", 1200, 1, 1) for i in range(7)]
    return s


def test_player_impacts_ranking():
    imp = player_impacts(squad(), ABS_CFG)
    assert imp["st"].attack > imp["mf"].attack > imp["p0"].attack
    assert imp["gk"].defence > 0.15 and imp["st"].defence == 0


def test_absence_effect():
    none = absence_effect(None, squad(), ABS_CFG)
    assert none.attack_mult == 1 and not none.known
    e = absence_effect([InjuryRecord("T", "st", "Striker", "Missing Fixture"),
                        InjuryRecord("T", "gk", "Keeper", "Missing Fixture")], squad(), ABS_CFG)
    assert e.known and 0.7 <= e.attack_mult < 0.95 and e.defence_mult > 1.05
    assert "Striker" in e.key_missing and "Keeper" in e.key_missing
    q = absence_effect([InjuryRecord("T", "st", "Striker", "Questionable")], squad(), ABS_CFG)
    assert e.attack_mult < q.attack_mult < 1
    big = absence_effect([InjuryRecord("T", p.player_id, p.player_name, "Missing Fixture") for p in squad()],
                         squad(), ABS_CFG)
    assert big.attack_mult == 0.7 and big.defence_mult <= 1.3


def test_league_strength_shift():
    cfg = {"uefa_coefficients": {"ENG": 115, "CZE": 49}, "default_coefficient": 35, "gamma": 0.3}
    assert league_strength("ENG", cfg) > league_strength("CZE", cfg) > league_strength("XXX", cfg)
    s = cup_log_rate_shift("ENG", "CZE", cfg)
    assert s == pytest.approx(0.3 * math.log(115 / 49))
    assert cup_log_rate_shift("ENG", "ENG", cfg) == 0
