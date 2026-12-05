"""football-data.org v4 (free: 10 req/min, PL, PD, SA, BL1, FL1, CL, ...)."""
from __future__ import annotations

from datetime import date, datetime

from ..config import Competition, Config
from ..db import Database
from ..http import ApiClient
from ..records import FINISHED, SCHEDULED, MatchRecord
from .base import Provider

PLAYED = {"FINISHED", "AWARDED"}
UPCOMING = {"SCHEDULED", "TIMED"}


def _goals(score: dict) -> tuple[int | None, int | None]:
    """Výsledek po 90 minutách (sázky se vyhodnocují bez prodloužení)."""
    part = score.get("regularTime") or score.get("fullTime") or {}
    return part.get("home"), part.get("away")


def parse_match(m: dict, comp: Competition, season: int | None, season_of) -> MatchRecord:
    when = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
    status = m.get("status", "")
    hg, ag = _goals(m.get("score") or {})
    done = status in PLAYED and hg is not None and ag is not None
    return MatchRecord(
        competition=comp.code,
        season=season if season is not None else season_of(when),
        utc_date=when,
        home=(m.get("homeTeam") or {}).get("name") or "",
        away=(m.get("awayTeam") or {}).get("name") or "",
        status=FINISHED if done else (SCHEDULED if status in UPCOMING else status),
        home_goals=hg if done else None, away_goals=ag if done else None,
        source="football_data_org", source_id=str(m.get("id", "")),
        round=str(m.get("matchday") or m.get("stage") or ""))


class FootballDataOrg(Provider):
    name = "football_data_org"
    data_types = ("results", "fixtures")

    def __init__(self, config: Config, db: Database, client: ApiClient | None = None):
        super().__init__(config)
        key = config.api_key(self.name)
        self.client = client or ApiClient(
            self.name, config.get("providers.football_data_org.base_url", "https://api.football-data.org/v4"),
            db, headers={"X-Auth-Token": key or ""},
            requests_per_minute=int(config.get("providers.football_data_org.requests_per_minute", 10)))

    def available(self) -> bool:
        return self.config.api_key(self.name) is not None

    def get_results(self, comp: Competition, season: int) -> list[MatchRecord]:
        code = comp.source_id(self.name)
        ttl = None if season < self.config.current_season() else float(
            self.config.get("cache_ttl_hours.results_current", 6))
        data = self.client.get(f"competitions/{code}/matches", {"season": season}, ttl_hours=ttl)
        recs = [parse_match(m, comp, season, self.config.season_of) for m in data.get("matches", [])]
        return [r for r in recs if r.is_finished and r.home and r.away]

    def get_fixtures(self, comp: Competition, date_from: date, date_to: date) -> list[MatchRecord]:
        code = comp.source_id(self.name)
        data = self.client.get(f"competitions/{code}/matches",
                               {"dateFrom": date_from.isoformat(), "dateTo": date_to.isoformat()},
                               ttl_hours=float(self.config.get("cache_ttl_hours.fixtures", 12)))
        recs = [parse_match(m, comp, None, self.config.season_of) for m in data.get("matches", [])]
        return [r for r in recs if r.status == SCHEDULED and r.home and r.away]
