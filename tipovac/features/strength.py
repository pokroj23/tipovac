"""Útočná a obranná síla relativně k průměru ligy (zvlášť doma a venku)."""
from __future__ import annotations

import pandas as pd

from ..timeutil import to_utc


def relative_strength(matches: pd.DataFrame, competition: str, season: int, as_of=None) -> pd.DataFrame:
    """attack_* > 1 = lepší útok než průměr; defence_* > 1 = inkasuje víc než průměr (slabší obrana)."""
    m = matches.dropna(subset=["home_goals"])
    m = m[(m["competition"] == competition) & (m["season"] == season)]
    if as_of is not None:
        m = m[m["utc_date"] < to_utc(as_of)]
    cols = ["team", "attack_home", "defence_home", "attack_away", "defence_away", "attack", "defence"]
    if m.empty:
        return pd.DataFrame(columns=cols)
    avg_hg, avg_ag = m["home_goals"].mean(), m["away_goals"].mean()
    avg_all = (avg_hg + avg_ag) / 2
    home = m.groupby("home").agg(h_gf=("home_goals", "mean"), h_ga=("away_goals", "mean"), h_n=("home_goals", "size"))
    away = m.groupby("away").agg(a_gf=("away_goals", "mean"), a_ga=("home_goals", "mean"), a_n=("away_goals", "size"))
    t = home.join(away, how="outer").fillna({"h_n": 0, "a_n": 0})
    t["attack_home"] = t["h_gf"] / avg_hg
    t["defence_home"] = t["h_ga"] / avg_ag
    t["attack_away"] = t["a_gf"] / avg_ag
    t["defence_away"] = t["a_ga"] / avg_hg
    n = t["h_n"] + t["a_n"]
    t["attack"] = (t["h_gf"].fillna(0) * t["h_n"] + t["a_gf"].fillna(0) * t["a_n"]) / n / avg_all
    t["defence"] = (t["h_ga"].fillna(0) * t["h_n"] + t["a_ga"].fillna(0) * t["a_n"]) / n / avg_all
    return t.reset_index(names="team")[cols]
