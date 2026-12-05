"""Společné datové struktury vracené providery."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

FINISHED = "FINISHED"
SCHEDULED = "SCHEDULED"

# Standardizované trhy a výběry
MARKETS = {
    "1X2": ("1", "X", "2"),
    "DC": ("1X", "12", "X2"),
    "OU1.5": ("Over", "Under"),
    "OU2.5": ("Over", "Under"),
    "OU3.5": ("Over", "Under"),
    "BTTS": ("Yes", "No"),
}


@dataclass
class OddsQuote:
    market: str          # klíč z MARKETS
    selection: str       # např. "1", "Over", "Yes"
    price: float         # desetinný kurz
    bookmaker: str       # "avg", "max", "b365", "pinnacle", ...
    is_closing: bool = False


@dataclass
class MatchRecord:
    competition: str
    season: int
    utc_date: datetime   # timezone-aware (UTC)
    home: str            # název týmu tak, jak ho vrací zdroj
    away: str
    status: str = SCHEDULED
    home_goals: int | None = None   # výsledek po 90 minutách
    away_goals: int | None = None
    source: str = ""
    source_id: str = ""
    round: str = ""
    odds: list[OddsQuote] = field(default_factory=list)

    @property
    def is_finished(self) -> bool:
        return self.status == FINISHED and self.home_goals is not None and self.away_goals is not None


@dataclass
class InjuryRecord:
    team: str
    player_id: str
    player_name: str
    status: str          # "Missing Fixture" | "Questionable"
    reason: str = ""


@dataclass
class PlayerStat:
    team: str
    player_id: str
    player_name: str
    position: str        # G | D | M | F
    minutes: int = 0
    goals: int = 0
    assists: int = 0
    appearances: int = 0
