"""The Odds API v4 (free: 500 kreditů/měsíc; 1 kredit = 1 trh × 1 region)."""
from __future__ import annotations

from datetime import datetime

from ..config import Competition, Config
from ..db import Database
from ..http import ApiClient
from ..records import SCHEDULED, MatchRecord
from .base import Provider, aggregate_quotes

KEEP_BOOKMAKERS = {"pinnacle": "pinnacle", "bet365": "b365"}


def parse_events(events: list[dict], comp: Competition, season_of) -> list[MatchRecord]:
    out = []
    for ev in events:
        home, away = ev.get("home_team"), ev.get("away_team")
        if not home or not away:
            continue
        per_bm: dict[str, dict[tuple[str, str], float]] = {}
        for bm in ev.get("bookmakers", []):
            key = KEEP_BOOKMAKERS.get(bm.get("key", ""), bm.get("key", ""))
            prices = per_bm.setdefault(key, {})
            for market in bm.get("markets", []):
                mkey = market.get("key")
                for o in market.get("outcomes", []):
                    name, price = o.get("name"), o.get("price")
                    if mkey == "h2h":
                        sel = "1" if name == home else "2" if name == away else "X" if name == "Draw" else None
                        if sel:
                            prices[("1X2", sel)] = price
                    elif mkey == "totals" and name in ("Over", "Under"):
                        point = o.get("point")
                        if point in (1.5, 2.5, 3.5):
                            prices[(f"OU{point}", name)] = price
                    elif mkey == "btts" and name in ("Yes", "No"):
                        prices[("BTTS", name)] = price
        when = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        out.append(MatchRecord(comp.code, season_of(when), when, home, away, SCHEDULED,
                               source="odds_api", source_id=str(ev.get("id", "")),
                               odds=aggregate_quotes(per_bm, keep=KEEP_BOOKMAKERS.values())))
    return out


class OddsApi(Provider):
    name = "odds_api"
    data_types = ("odds",)

    def __init__(self, config: Config, db: Database, client: ApiClient | None = None):
        super().__init__(config)
        key = config.api_key(self.name)
        self.client = client or ApiClient(
            self.name, config.get("providers.odds_api.base_url", "https://api.the-odds-api.com/v4"), db,
            secret_params={"apiKey": key or ""},
            quota_limit=int(config.get("providers.odds_api.monthly_limit", 500)), quota_period="month")

    def available(self) -> bool:
        return self.config.api_key(self.name) is not None

    def get_odds(self, comp: Competition, fixtures: list[MatchRecord]) -> list[MatchRecord]:
        markets = list(self.config.get("providers.odds_api.markets", ["h2h", "totals"]))
        regions = str(self.config.get("providers.odds_api.regions", "eu"))
        cost = len(markets) * len(regions.split(","))
        data = self.client.get(f"sports/{comp.source_id(self.name)}/odds",
                               {"regions": regions, "markets": ",".join(markets), "oddsFormat": "decimal",
                                "dateFormat": "iso"},
                               ttl_hours=float(self.config.get("cache_ttl_hours.odds", 1)), cost=cost)
        return parse_events(data if isinstance(data, list) else [], comp, self.config.season_of)
