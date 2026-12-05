"""Průběžně aktualizovaný Elo rating (globální přes ligy i poháry)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd


def mov_multiplier(goal_diff: int) -> float:
    """Násobitel K podle rozdílu skóre (styl World Football Elo)."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8


def expected_score(r_home: float, r_away: float, home_adv: float = 0.0) -> float:
    return 1.0 / (1.0 + 10 ** (-(r_home + home_adv - r_away) / 400))


@dataclass
class EloSystem:
    k: float = 20.0
    home_advantage: float = 65.0
    season_regression: float = 0.2
    default_initial: float = 1450.0
    initial_by_country: dict[str, float] = field(default_factory=dict)
    cup_k_multiplier: float = 1.0
    team_country: dict[str, str | None] = field(default_factory=dict)
    ratings: dict[str, float] = field(default_factory=dict)
    last_season: dict[str, int] = field(default_factory=dict)
    n_matches: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict, team_country: dict[str, str | None] | None = None) -> "EloSystem":
        return cls(k=float(cfg.get("k", 20)), home_advantage=float(cfg.get("home_advantage", 65)),
                   season_regression=float(cfg.get("season_regression", 0.2)),
                   default_initial=float(cfg.get("default_initial", 1450)),
                   initial_by_country=dict(cfg.get("initial_by_country") or {}),
                   cup_k_multiplier=float(cfg.get("cup_k_multiplier", 1.0)),
                   team_country=dict(team_country or {}))

    def initial(self, team: str) -> float:
        country = self.team_country.get(team)
        return float(self.initial_by_country.get(country, self.default_initial)) if country else self.default_initial

    def rating(self, team: str) -> float:
        return self.ratings.get(team, self.initial(team))

    def _season_check(self, team: str, season: int) -> None:
        last = self.last_season.get(team)
        if last is not None and season > last and team in self.ratings:
            mean = self.initial(team)
            self.ratings[team] = mean + (self.ratings[team] - mean) * (1 - self.season_regression)
        self.last_season[team] = max(season, last or season)

    def update(self, home: str, away: str, home_goals: int, away_goals: int, season: int,
               is_cup: bool = False, neutral: bool = False) -> tuple[float, float]:
        """Aktualizuje ratingy; vrací ratingy PŘED zápasem."""
        self._season_check(home, season)
        self._season_check(away, season)
        rh, ra = self.rating(home), self.rating(away)
        exp_h = expected_score(rh, ra, 0.0 if neutral else self.home_advantage)
        actual = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
        k = self.k * mov_multiplier(home_goals - away_goals) * (self.cup_k_multiplier if is_cup else 1.0)
        delta = k * (actual - exp_h)
        self.ratings[home] = rh + delta
        self.ratings[away] = ra - delta
        self.n_matches[home] = self.n_matches.get(home, 0) + 1
        self.n_matches[away] = self.n_matches.get(away, 0) + 1
        return rh, ra

    def diff(self, home: str, away: str, neutral: bool = False) -> float:
        """Elo rozdíl včetně domácí výhody (vstup pro model 1X2)."""
        return self.rating(home) + (0.0 if neutral else self.home_advantage) - self.rating(away)

    def process(self, matches: pd.DataFrame, cup_competitions: set[str] = frozenset()) -> pd.DataFrame:
        """Projde odehrané zápasy chronologicky. Vrací pre-match ratingy (bez úniku budoucích dat)."""
        m = matches.dropna(subset=["home_goals"]).sort_values("utc_date", kind="stable")
        rows = []
        for r in m.itertuples(index=False):
            is_cup = r.competition in cup_competitions
            rh, ra = self.update(r.home, r.away, int(r.home_goals), int(r.away_goals), int(r.season), is_cup)
            rows.append((r.match_key, rh, ra, rh + self.home_advantage - ra,
                         0 if r.home_goals > r.away_goals else 1 if r.home_goals == r.away_goals else 2,
                         r.utc_date))
        return pd.DataFrame(rows, columns=["match_key", "elo_home", "elo_away", "elo_diff", "outcome", "utc_date"])

    def prob_home_win_like(self, home: str, away: str) -> float:
        return expected_score(self.rating(home), self.rating(away), self.home_advantage)


def elo_to_goal_rates(diff: float, avg_home: float = 1.5, avg_away: float = 1.2, k: float = 0.9) -> tuple[float, float]:
    """Hrubý převod Elo rozdílu na očekávané góly (záloha, když chybí Dixon-Coles)."""
    x = k * (diff - 65) / 400
    return avg_home * math.exp(x / 2), avg_away * math.exp(-x / 2)
