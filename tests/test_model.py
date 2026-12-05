from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import synthetic_league
from tipovac.features.absences import AbsenceEffect
from tipovac.model.dixon_coles import fit_dixon_coles, score_matrix, tau
from tipovac.model.elo_model import EloOutcomeModel
from tipovac.model.ensemble import MatchComponents, blend, finalize
from tipovac.model.markets import (expected_goals, markets_from_matrix, outcome_probs, rescale_to_1x2,
                                   top_scores)
from tipovac.model.predictor import Predictor


def test_score_matrix_sums_to_one_and_shape():
    m = score_matrix(1.6, 1.1, -0.1, 6)
    assert m.shape == (7, 7)
    assert m.sum() == pytest.approx(1.0)
    assert (m >= 0).all()


def test_rho_correction_effect():
    no = score_matrix(1.2, 1.0, 0.0)
    neg = score_matrix(1.2, 1.0, -0.15)
    # záporné rho zvyšuje 0:0 a 1:1, snižuje 1:0 a 0:1
    assert neg[0, 0] > no[0, 0] and neg[1, 1] > no[1, 1]
    assert neg[1, 0] < no[1, 0] and neg[0, 1] < no[0, 1]
    t = tau(np.array([0, 3]), np.array([0, 2]), np.array([1.0, 1.0]), np.array([1.0, 1.0]), -0.1)
    assert t[0] == pytest.approx(1.1) and t[1] == 1


def test_markets_consistency():
    m = score_matrix(1.7, 0.9, -0.08)
    mk = markets_from_matrix(m)
    assert mk[("1X2", "1")] + mk[("1X2", "X")] + mk[("1X2", "2")] == pytest.approx(1)
    assert mk[("DC", "1X")] == pytest.approx(mk[("1X2", "1")] + mk[("1X2", "X")])
    assert mk[("OU2.5", "Over")] + mk[("OU2.5", "Under")] == pytest.approx(1)
    assert mk[("OU1.5", "Over")] > mk[("OU2.5", "Over")] > mk[("OU3.5", "Over")]
    assert mk[("BTTS", "Yes")] == pytest.approx(m[1:, 1:].sum())
    assert mk[("OU1.5", "Under")] == pytest.approx(m[0, 0] + m[1, 0] + m[0, 1])
    ts = top_scores(m, 3)
    assert len(ts) == 3 and ts[0][1] >= ts[1][1] >= ts[2][1]
    assert ts[0][1] == pytest.approx(m.max())
    xh, xa = expected_goals(m)
    assert 1.4 < xh < 1.8 and 0.7 < xa < 1.0


def test_rescale_to_target():
    m = score_matrix(1.5, 1.2, -0.05)
    target = np.array([0.5, 0.3, 0.2])
    r = rescale_to_1x2(m, target)
    assert outcome_probs(r) == pytest.approx(target)
    assert r.sum() == pytest.approx(1)


def test_dixon_coles_recovers_strengths():
    df = synthetic_league(n_teams=10, rounds=4, seed=3)
    as_of = df["utc_date"].max() + pd.Timedelta(days=1)
    p = fit_dixon_coles(df, as_of, xi=0.0, ridge=0.0)
    assert p.home == pytest.approx(0.25, abs=0.12)
    # nejsilnější tým má nejvyšší útok a nejlepší obranu
    assert p.attack[p.index["Team00"]] > p.attack[p.index["Team09"]]
    assert p.defence[p.index["Team00"]] < p.defence[p.index["Team09"]]
    assert abs(p.attack.sum()) < 0.05
    corr = np.corrcoef(p.attack, np.linspace(0.4, -0.4, 10))[0, 1]
    assert corr > 0.9


def test_dixon_coles_ignores_future_matches():
    df = synthetic_league(n_teams=6, rounds=2, seed=5)
    cut = df["utc_date"].iloc[len(df) // 2]
    p1 = fit_dixon_coles(df, cut, xi=0.0)
    p2 = fit_dixon_coles(df[df["utc_date"] < cut], cut, xi=0.0)
    assert p1.n_matches == p2.n_matches
    assert p1.attack == pytest.approx(p2.attack, abs=1e-4)


def test_elo_outcome_model_fit_and_monotonic():
    rng = np.random.default_rng(0)
    true = EloOutcomeModel(0.006, -1.0, 0.25)
    d = rng.normal(60, 150, 4000)
    o = np.array([rng.choice(3, p=p) for p in true.probs(d)])
    fit = EloOutcomeModel().fit(d, o)
    assert fit.beta == pytest.approx(0.006, rel=0.2)
    p = fit.probs([-200, 0, 200])
    assert p[0, 0] < p[1, 0] < p[2, 0]
    assert p.sum(axis=1) == pytest.approx(np.ones(3))


def test_blend_weights():
    a, b = np.array([0.6, 0.25, 0.15]), np.array([0.4, 0.3, 0.3])
    assert blend(a, b, 1.0) == pytest.approx(a)
    assert blend(a, b, 0.0) == pytest.approx(b)
    assert blend(None, b, 0.7) == pytest.approx(b)
    assert blend(a, b, 0.5) == pytest.approx((a + b) / 2)


def comp(**kw):
    base = dict(competition="PL", home="A", away="B", log_lam=np.log(1.5), log_mu=np.log(1.1), rho=-0.05,
                strength_diff=0.0, p_elo=np.array([0.45, 0.28, 0.27]), dc_used=True, elo_home=1600,
                elo_away=1550, elo_diff=115)
    base.update(kw)
    return MatchComponents(**base)


def test_finalize_absences_and_cup_shift():
    base = finalize(comp(), 0.6, 0.3)
    assert base.p_final.sum() == pytest.approx(1)
    assert outcome_probs(base.matrix) == pytest.approx(base.p_final)
    weak = finalize(comp(abs_home=AbsenceEffect(0.8, 1.1, ["Striker"], 2, True)), 0.6, 0.3)
    assert weak.p_final[0] < base.p_final[0]
    assert weak.lam < base.lam and weak.mu > base.mu
    cup = finalize(comp(competition="CL", strength_diff=0.8), 0.6, 0.5)
    assert cup.p_final[0] > base.p_final[0]
    assert finalize(comp(competition="CL", strength_diff=0.8), 0.6, 0.0).p_final == pytest.approx(base.p_final)


def test_predictor_end_to_end(config):
    df = synthetic_league(n_teams=10, rounds=4, seed=7)
    as_of = df["utc_date"].max() + pd.Timedelta(days=1)
    pred = Predictor(config, {f"Team{i:02d}": "ENG" for i in range(10)}).fit(df, as_of)
    assert "PL" in pred.dc
    strong = pred.predict("PL", "Team00", "Team09")
    weak = pred.predict("PL", "Team09", "Team00")
    assert strong.p_final[0] > 0.55 and weak.p_final[2] > weak.p_final[0]
    assert strong.comp.dc_used
    # pohár: tým z neznámé ligy → DC částečně, Elo fallback funguje
    cup = pred.predict("CL", "Team00", "Foreign FC")
    assert cup.p_final.sum() == pytest.approx(1)
    # liga bez dat → Elo fallback
    cz = pred.predict("CZ", "X", "Y")
    assert not cz.comp.dc_used and cz.p_final.sum() == pytest.approx(1)
