"""Tabulka soutěže: pořadí, body, body na zápas."""
from __future__ import annotations

import pandas as pd

from ..timeutil import to_utc


def _before(matches: pd.DataFrame, as_of) -> pd.DataFrame:
    if as_of is None:
        return matches
    return matches[matches["utc_date"] < to_utc(as_of)]


def league_table(matches: pd.DataFrame, competition: str, season: int, as_of=None) -> pd.DataFrame:
    """Tabulka z odehraných zápasů (pouze zápasy před as_of)."""
    m = _before(matches, as_of)
    m = m[(m["competition"] == competition) & (m["season"] == season)].dropna(subset=["home_goals"])
    cols = ["team", "played", "won", "drawn", "lost", "gf", "ga", "gd", "points", "ppg", "rank"]
    if m.empty:
        return pd.DataFrame(columns=cols)
    hg, ag = m["home_goals"].astype(int), m["away_goals"].astype(int)
    home = pd.DataFrame({"team": m["home"], "gf": hg, "ga": ag,
                         "won": (hg > ag).astype(int), "drawn": (hg == ag).astype(int), "lost": (hg < ag).astype(int)})
    away = pd.DataFrame({"team": m["away"], "gf": ag, "ga": hg,
                         "won": (ag > hg).astype(int), "drawn": (ag == hg).astype(int), "lost": (ag < hg).astype(int)})
    t = pd.concat([home, away]).groupby("team").sum()
    t["played"] = t["won"] + t["drawn"] + t["lost"]
    t["gd"] = t["gf"] - t["ga"]
    t["points"] = 3 * t["won"] + t["drawn"]
    t["ppg"] = t["points"] / t["played"]
    t = t.reset_index().sort_values(["points", "gd", "gf", "team"], ascending=[False, False, False, True])
    t["rank"] = range(1, len(t) + 1)
    return t[cols].reset_index(drop=True)
