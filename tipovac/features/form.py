"""Forma týmu s exponenciálním útlumem a gólové statistiky doma/venku."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..timeutil import to_utc


def team_matches(matches: pd.DataFrame, team: str, as_of=None) -> pd.DataFrame:
    """Odehrané zápasy týmu před as_of z pohledu týmu, od nejnovějšího."""
    m = matches.dropna(subset=["home_goals"])
    if as_of is not None:
        m = m[m["utc_date"] < to_utc(as_of)]
    is_home = m["home"] == team
    is_away = m["away"] == team
    m = m[is_home | is_away]
    home = is_home.loc[m.index]
    gf = np.where(home, m["home_goals"], m["away_goals"]).astype(int)
    ga = np.where(home, m["away_goals"], m["home_goals"]).astype(int)
    out = pd.DataFrame({
        "utc_date": m["utc_date"].reset_index(drop=True), "competition": m["competition"].to_numpy(),
        "season": m["season"].to_numpy(), "venue": np.where(home, "H", "A"),
        "opponent": np.where(home, m["away"], m["home"]), "gf": gf, "ga": ga,
    })
    out["points"] = np.select([out["gf"] > out["ga"], out["gf"] == out["ga"]], [3, 1], 0)
    out["result"] = np.select([out["gf"] > out["ga"], out["gf"] == out["ga"]], ["W", "D"], "L")
    return out.sort_values("utc_date", ascending=False).reset_index(drop=True)


def decay_weights(n: int, decay: float) -> np.ndarray:
    """Váhy od nejnovějšího zápasu: 1, decay, decay^2, ..."""
    return decay ** np.arange(n)


@dataclass
class Form:
    n: int
    ppg: float          # vážené body na zápas
    gf: float           # vážené vstřelené góly na zápas
    ga: float
    sequence: str       # např. "WDLWW" (nejnovější vlevo)


def form(matches: pd.DataFrame, team: str, as_of=None, n: int = 5, decay: float = 0.85,
         tm: pd.DataFrame | None = None) -> Form:
    tm = team_matches(matches, team, as_of) if tm is None else tm
    last = tm.head(n)
    if last.empty:
        return Form(0, float("nan"), float("nan"), float("nan"), "")
    w = decay_weights(len(last), decay)
    w = w / w.sum()
    return Form(len(last), float(np.dot(w, last["points"])), float(np.dot(w, last["gf"])),
                float(np.dot(w, last["ga"])), "".join(last["result"]))


@dataclass
class GoalStats:
    home_gf: float
    home_ga: float
    away_gf: float
    away_ga: float
    n_home: int
    n_away: int

    @property
    def gf(self) -> float:
        n = self.n_home + self.n_away
        return (self.home_gf * self.n_home + self.away_gf * self.n_away) / n if n else float("nan")

    @property
    def ga(self) -> float:
        n = self.n_home + self.n_away
        return (self.home_ga * self.n_home + self.away_ga * self.n_away) / n if n else float("nan")


def goal_stats(matches: pd.DataFrame, team: str, as_of=None, season: int | None = None,
               competition: str | None = None, tm: pd.DataFrame | None = None) -> GoalStats:
    tm = team_matches(matches, team, as_of) if tm is None else tm
    if season is not None:
        tm = tm[tm["season"] == season]
    if competition is not None:
        tm = tm[tm["competition"] == competition]
    h, a = tm[tm["venue"] == "H"], tm[tm["venue"] == "A"]

    def mean(s):
        return float(s.mean()) if len(s) else float("nan")
    return GoalStats(mean(h["gf"]), mean(h["ga"]), mean(a["gf"]), mean(a["ga"]), len(h), len(a))
