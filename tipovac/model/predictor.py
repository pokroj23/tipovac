"""Natrénování modelů k danému datu a výpočet predikcí zápasů."""
from __future__ import annotations

import logging
from datetime import timedelta

import numpy as np
import pandas as pd

from ..config import Config
from ..features.absences import AbsenceEffect
from ..features.elo import EloSystem, elo_to_goal_rates
from ..features.league_strength import league_strength
from ..timeutil import to_utc
from .dixon_coles import DCParams, fit_dixon_coles
from .elo_model import EloOutcomeModel
from .ensemble import MatchComponents, MatchPrediction, finalize

log = logging.getLogger(__name__)


class Predictor:
    def __init__(self, config: Config, team_country: dict[str, str | None] | None = None,
                 xi: float | None = None):
        self.config = config
        self.team_country = dict(team_country or {})
        self.cup_codes = {c.code for c in config.cups()}
        self.league_of_country = {c.country: c.code for c in config.leagues() if c.country}
        self.xi = float(config.get("model.dc_xi", 0.0019) if xi is None else xi)
        self.ridge = float(config.get("model.dc_ridge", 0.01))
        self.history_days = int(config.get("model.dc_history_days", 730))
        self.min_matches = int(config.get("model.dc_min_matches", 60))
        self.max_goals = int(config.get("model.max_goals", 6))
        self.dc: dict[str, DCParams] = {}
        self.league_avgs: dict[str, tuple[float, float]] = {}
        self.elo: EloSystem | None = None
        self.elo_model = EloOutcomeModel()
        self.as_of: pd.Timestamp | None = None

    # --- trénink -------------------------------------------------------------
    def fit(self, history: pd.DataFrame, as_of, elo: EloSystem | None = None,
            elo_train: pd.DataFrame | None = None, refit_outcome_model: bool = True) -> "Predictor":
        """history = odehrané zápasy; použijí se jen ty s utc_date < as_of (žádný únik dat)."""
        as_of = to_utc(as_of)
        self.as_of = as_of
        hist = history.dropna(subset=["home_goals"])
        hist = hist[hist["utc_date"] < as_of]

        if elo is None:
            elo = EloSystem.from_config(self.config.section("elo"), self.team_country)
            elo_train = elo.process(hist, self.cup_codes)
        self.elo = elo
        if refit_outcome_model and elo_train is not None and len(elo_train):
            tr = elo_train[(elo_train["utc_date"] < as_of) &
                           (elo_train["utc_date"] >= as_of - timedelta(days=3 * 365))]
            self.elo_model = EloOutcomeModel().fit(tr["elo_diff"], tr["outcome"])

        prev = self.dc
        self.dc = {}
        start = as_of - timedelta(days=self.history_days)
        for code in self.config.competitions:
            if code in self.cup_codes:
                continue
            sub = hist[(hist["competition"] == code) & (hist["utc_date"] >= start)]
            if len(sub):
                self.league_avgs[code] = (float(sub["home_goals"].mean()), float(sub["away_goals"].mean()))
            if len(sub) < self.min_matches:
                continue
            try:
                self.dc[code] = fit_dixon_coles(sub, as_of, self.xi, self.ridge, init=prev.get(code))
            except Exception as exc:  # noqa: BLE001
                log.warning("Dixon-Coles pro %s selhal: %s", code, exc)
        return self

    # --- predikce -------------------------------------------------------------
    def _team_league(self, team: str, fallback: str | None) -> str | None:
        country = self.team_country.get(team)
        lg = self.league_of_country.get(country) if country else None
        return lg or fallback

    def components(self, competition: str, home: str, away: str,
                   abs_home: AbsenceEffect | None = None, abs_away: AbsenceEffect | None = None,
                   neutral: bool = False) -> MatchComponents:
        assert self.elo is not None, "Nejdřív zavolej fit()"
        is_cup = competition in self.cup_codes
        diff = self.elo.diff(home, away, neutral)
        p_elo = self.elo_model.probs(diff)
        ls_cfg = self.config.section("league_strength")
        unk_a = float(self.config.get("model.dc_unknown_attack", -0.15))
        unk_d = float(self.config.get("model.dc_unknown_defence", 0.15))

        dc_used = False
        rho = -0.05
        strength_diff = 0.0
        if not is_cup:
            params = self.dc.get(competition)
            if params is not None:
                lam, mu = params.rates(home, away, neutral, unk_a, unk_d)
                log_lam, log_mu, rho, dc_used = np.log(lam), np.log(mu), params.rho, True
        else:
            lg_h, lg_a = self._team_league(home, None), self._team_league(away, None)
            p_h, p_a = self.dc.get(lg_h) if lg_h else None, self.dc.get(lg_a) if lg_a else None
            known = [p for p in (p_h, p_a) if p is not None]
            if known:
                c = float(np.mean([p.intercept for p in known]))
                h = 0.0 if neutral else float(np.mean([p.home for p in known]))
                rho = float(np.mean([p.rho for p in known]))
                ah, dh = p_h.team_params(home) if p_h else (0.0, 0.0)
                aa, da = p_a.team_params(away) if p_a else (0.0, 0.0)
                log_lam, log_mu = c + h + ah + da, c + aa + dh
                strength_diff = (league_strength(self.team_country.get(home), ls_cfg)
                                 - league_strength(self.team_country.get(away), ls_cfg))
                dc_used = True
        if not dc_used:
            avg_h, avg_a = self.league_avgs.get(competition, (1.5, 1.2))
            lam, mu = elo_to_goal_rates(diff, avg_h, avg_a)
            log_lam, log_mu = np.log(lam), np.log(mu)

        return MatchComponents(competition, home, away, float(log_lam), float(log_mu), float(rho),
                               float(strength_diff), p_elo, dc_used, self.elo.rating(home), self.elo.rating(away),
                               float(diff), abs_home or AbsenceEffect(), abs_away or AbsenceEffect())

    def predict(self, competition: str, home: str, away: str, abs_home: AbsenceEffect | None = None,
                abs_away: AbsenceEffect | None = None, w_dc: float | None = None,
                gamma: float | None = None) -> MatchPrediction:
        comp = self.components(competition, home, away, abs_home, abs_away)
        w = float(self.config.get("model.ensemble_weight_dc", 0.65) if w_dc is None else w_dc)
        g = float(self.config.get("league_strength.gamma", 0.3) if gamma is None else gamma)
        return finalize(comp, w, g, self.max_goals)
