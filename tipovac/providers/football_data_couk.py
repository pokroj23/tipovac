"""football-data.co.uk – volně dostupné CSV s výsledky a kurzy (bez API klíče).

* /mmz4281/{2526}/{E0}.csv – výsledky sezóny + kurzy (otevírací i uzavírací)
* /fixtures.csv             – nadcházející zápasy hlavních lig s kurzy 1X2 a O/U 2.5
"""
from __future__ import annotations

import io
import math
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from ..config import Competition, Config
from ..db import Database
from ..http import ApiClient
from ..records import FINISHED, SCHEDULED, MatchRecord, OddsQuote
from .base import Provider

UK_TZ = ZoneInfo("Europe/London")

# prefix sloupce -> název sázkovky
BOOKMAKERS = {"Avg": "avg", "Max": "max", "B365": "b365", "PS": "pinnacle"}
OU_BOOKMAKERS = {"Avg": "avg", "Max": "max", "B365": "b365", "P": "pinnacle"}


def season_code(season: int) -> str:
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or f <= 1.0 else f


def parse_odds(row: pd.Series) -> list[OddsQuote]:
    quotes: list[OddsQuote] = []
    for closing in (False, True):
        c = "C" if closing else ""
        for prefix, bm in BOOKMAKERS.items():
            for sel, suffix in (("1", "H"), ("X", "D"), ("2", "A")):
                p = _num(row.get(f"{prefix}{c}{suffix}"))
                if p:
                    quotes.append(OddsQuote("1X2", sel, p, bm, closing))
        for prefix, bm in OU_BOOKMAKERS.items():
            for sel, sign in (("Over", ">"), ("Under", "<")):
                p = _num(row.get(f"{prefix}{c}{sign}2.5"))
                if p:
                    quotes.append(OddsQuote("OU2.5", sel, p, bm, closing))
    return quotes


def parse_date(d: str, t: str | None) -> datetime:
    day = datetime.strptime(d.strip(), "%d/%m/%Y" if len(d.strip()) == 10 else "%d/%m/%y")
    if t and isinstance(t, str) and ":" in t:
        hh, mm = t.strip().split(":")[:2]
        local = day.replace(hour=int(hh), minute=int(mm), tzinfo=UK_TZ)
    else:
        local = day.replace(hour=15, tzinfo=UK_TZ)
    return local.astimezone(timezone.utc)


def read_csv_text(text: str) -> pd.DataFrame:
    text = text.lstrip("﻿")
    return pd.read_csv(io.StringIO(text), on_bad_lines="skip")


class FootballDataCoUk(Provider):
    name = "football_data_couk"
    data_types = ("results", "fixtures", "odds")

    def __init__(self, config: Config, db: Database, client: ApiClient | None = None):
        super().__init__(config)
        base = config.get("providers.football_data_couk.base_url", "https://www.football-data.co.uk")
        self.client = client or ApiClient(self.name, base, db, requests_per_minute=30)

    def _ttl_for(self, season: int) -> float | None:
        current = self.config.current_season()
        if season < current:
            return None  # dohraná sezóna se už nemění
        return float(self.config.get("cache_ttl_hours.results_current", 6))

    def _rows_to_records(self, df: pd.DataFrame, comp: Competition, season: int | None,
                         finished: bool) -> list[MatchRecord]:
        out: list[MatchRecord] = []
        for _, row in df.iterrows():
            if not isinstance(row.get("HomeTeam"), str) or not isinstance(row.get("Date"), str):
                continue
            when = parse_date(row["Date"], row.get("Time") if isinstance(row.get("Time"), str) else None)
            hg, ag = row.get("FTHG"), row.get("FTAG")
            done = finished and pd.notna(hg) and pd.notna(ag)
            out.append(MatchRecord(
                competition=comp.code,
                season=season if season is not None else self.config.season_of(when),
                utc_date=when, home=row["HomeTeam"].strip(), away=row["AwayTeam"].strip(),
                status=FINISHED if done else SCHEDULED,
                home_goals=int(hg) if done else None, away_goals=int(ag) if done else None,
                source=self.name, source_id=f"{row.get('Div')}:{row['Date']}:{row['HomeTeam']}",
                odds=parse_odds(row)))
        return out

    def get_results(self, comp: Competition, season: int) -> list[MatchRecord]:
        code = comp.source_id(self.name)
        text = self.client.get(f"mmz4281/{season_code(season)}/{code}.csv", ttl_hours=self._ttl_for(season),
                               raw=True)
        df = read_csv_text(text)
        return [m for m in self._rows_to_records(df, comp, season, finished=True) if m.is_finished]

    def _fixtures_df(self) -> pd.DataFrame:
        text = self.client.get("fixtures.csv", ttl_hours=float(self.config.get("cache_ttl_hours.fixtures", 12)),
                               raw=True)
        return read_csv_text(text)

    def get_fixtures(self, comp: Competition, date_from: date, date_to: date) -> list[MatchRecord]:
        df = self._fixtures_df()
        df = df[df["Div"] == comp.source_id(self.name)]
        recs = self._rows_to_records(df, comp, None, finished=False)
        return [m for m in recs if date_from <= m.utc_date.date() <= date_to]

    def get_odds(self, comp: Competition, fixtures: list[MatchRecord]) -> list[MatchRecord]:
        if not fixtures:
            return []
        lo = min(f.utc_date.date() for f in fixtures)
        hi = max(f.utc_date.date() for f in fixtures)
        return self.get_fixtures(comp, lo, hi)
