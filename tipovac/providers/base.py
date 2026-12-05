"""Společné rozhraní zdrojů dat."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Iterable

from ..config import Competition, Config
from ..records import InjuryRecord, MatchRecord, OddsQuote, PlayerStat

DATA_TYPES = ("results", "fixtures", "odds", "injuries", "players")


class ProviderError(RuntimeError):
    pass


class Provider:
    """Základní třída. Provider implementuje jen metody pro data, která poskytuje."""

    name = "base"
    data_types: tuple[str, ...] = ()

    def __init__(self, config: Config):
        self.config = config

    def available(self) -> bool:
        """Má provider vše potřebné (např. API klíč)?"""
        return True

    def supports(self, data_type: str, comp: Competition, season: int) -> bool:
        return (data_type in self.data_types and self.available()
                and comp.source_id(self.name) is not None)

    # --- data ---------------------------------------------------------------
    def get_results(self, comp: Competition, season: int) -> list[MatchRecord]:
        raise NotImplementedError

    def get_fixtures(self, comp: Competition, date_from: date, date_to: date) -> list[MatchRecord]:
        raise NotImplementedError

    def get_odds(self, comp: Competition, fixtures: list[MatchRecord]) -> list[MatchRecord]:
        """Vrátí zápasy (s vlastními názvy týmů) s vyplněným seznamem odds."""
        raise NotImplementedError

    def get_injuries(self, comp: Competition, fixture: MatchRecord) -> list[InjuryRecord]:
        raise NotImplementedError

    def get_player_stats(self, comp: Competition, season: int) -> list[PlayerStat]:
        raise NotImplementedError


def aggregate_quotes(per_bookmaker: dict[str, dict[tuple[str, str], float]],
                     is_closing: bool = False, keep: Iterable[str] = ()) -> list[OddsQuote]:
    """Z kurzů jednotlivých sázkovek udělá průměr ('avg'), maximum ('max')
    a ponechá vybrané sázkovky (keep)."""
    by_sel: dict[tuple[str, str], list[float]] = defaultdict(list)
    out: list[OddsQuote] = []
    keep = set(keep)
    for bm, prices in per_bookmaker.items():
        for (market, sel), price in prices.items():
            if price and price > 1.0:
                by_sel[(market, sel)].append(float(price))
                if bm in keep:
                    out.append(OddsQuote(market, sel, float(price), bm, is_closing))
    for (market, sel), prices in by_sel.items():
        out.append(OddsQuote(market, sel, round(sum(prices) / len(prices), 3), "avg", is_closing))
        out.append(OddsQuote(market, sel, max(prices), "max", is_closing))
    return out
