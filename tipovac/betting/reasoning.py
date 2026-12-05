"""Kontext týmů (forma, góly, pořadí) a krátké zdůvodnění tipu."""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from ..features.absences import AbsenceEffect
from ..features.form import Form, GoalStats, form, goal_stats, team_matches
from ..features.standings import league_table


@dataclass
class TeamContext:
    team: str
    form5: Form
    form10: Form
    goals: GoalStats            # aktuální sezóna (všechny soutěže)
    rank: int | None
    ppg: float | None
    elo: float


def build_context(history: pd.DataFrame, team: str, as_of, season: int, league: str | None,
                  elo: float, decay: float = 0.85, windows=(5, 10)) -> TeamContext:
    tm = team_matches(history, team, as_of)
    f5 = form(history, team, as_of, windows[0], decay, tm=tm)
    f10 = form(history, team, as_of, windows[1], decay, tm=tm)
    g = goal_stats(history, team, as_of, season=season, tm=tm)
    if g.n_home + g.n_away == 0:
        g = goal_stats(history, team, as_of, tm=tm.head(10))
    rank = ppg = None
    if league:
        table = league_table(history, league, season, as_of)
        row = table[table["team"] == team]
        if not row.empty:
            rank, ppg = int(row["rank"].iloc[0]), float(row["ppg"].iloc[0])
    return TeamContext(team, f5, f10, g, rank, ppg, elo)


def _f(x: float | None, nd: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}".replace(".", ",")


def absence_text(a: AbsenceEffect) -> str:
    if not a.known:
        return "neznámé"
    if a.key_missing:
        return ", ".join(a.key_missing[:3]) + ("…" if len(a.key_missing) > 3 else "")
    return "bez klíčových hráčů" if a.n_missing == 0 else f"{a.n_missing} hráčů, nikdo klíčový"


def explain(market: str, home: TeamContext, away: TeamContext, elo_diff: float,
            abs_home: AbsenceEffect, abs_away: AbsenceEffect, xg: tuple[float, float]) -> str:
    parts = [f"Forma 5 z.: {_f(home.form5.ppg)} vs {_f(away.form5.ppg)} b/z "
             f"({home.form5.sequence or '–'} / {away.form5.sequence or '–'})"]
    if market in ("1X2", "DC"):
        parts.append(f"Elo {'+' if elo_diff >= 0 else ''}{elo_diff:.0f} (vč. domácí výhody)")
        if home.rank and away.rank:
            parts.append(f"pořadí {home.rank}. vs {away.rank}.")
    else:
        parts.append(f"góly doma {_f(home.goals.home_gf)}:{_f(home.goals.home_ga)}, "
                     f"venku {_f(away.goals.away_gf)}:{_f(away.goals.away_ga)}")
        parts.append(f"očekávané góly {_f(xg[0], 2)}:{_f(xg[1], 2)}")
    if abs_home.known or abs_away.known:
        parts.append(f"absence: {absence_text(abs_home)} / {absence_text(abs_away)}")
    else:
        parts.append("absence neznámé")
    return "; ".join(parts)
