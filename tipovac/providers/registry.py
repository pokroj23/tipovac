"""Výběr zdroje dat podle konfigurace (sources.*), API klíčů a plánu."""
from __future__ import annotations

from ..config import Competition, Config
from ..db import Database
from .api_football import ApiFootball
from .base import Provider
from .football_data_couk import FootballDataCoUk
from .football_data_org import FootballDataOrg
from .odds_api import OddsApi

PROVIDER_CLASSES = {
    "football_data_couk": FootballDataCoUk,
    "football_data_org": FootballDataOrg,
    "api_football": ApiFootball,
    "odds_api": OddsApi,
}


class ProviderRegistry:
    def __init__(self, config: Config, db: Database, providers: dict[str, Provider] | None = None):
        self.config = config
        if providers is None:
            providers = {name: cls(config, db) for name, cls in PROVIDER_CLASSES.items()}
        self.providers = providers

    def candidates(self, data_type: str, comp: Competition, season: int) -> list[Provider]:
        order = self.config.get(f"sources.{data_type}", []) or []
        out = []
        for name in order:
            p = self.providers.get(name)
            if p is not None and p.supports(data_type, comp, season):
                out.append(p)
        return out

    def status(self) -> dict[str, str]:
        out = {}
        for name, p in self.providers.items():
            if not p.available():
                out[name] = "chybí API klíč"
            elif name == "api_football":
                out[name] = f"aktivní (plán {self.config.api_football_plan})"
            else:
                out[name] = "aktivní"
        return out
