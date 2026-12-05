"""API-Football v3 (api-sports.io).

Free plán: 100 req/den a jen starší sezóny (config: providers.api_football.free_seasons).
Pro plán: aktuální sezóna, zranění, statistiky hráčů a kurzy všech trhů.
"""
from __future__ import annotations

from datetime import date, datetime

from ..config import Competition, Config
from ..db import Database
from ..http import ApiClient, ApiError
from ..records import FINISHED, SCHEDULED, InjuryRecord, MatchRecord, PlayerStat
from .base import Provider, aggregate_quotes

PLAYED = {"FT", "AET", "PEN", "AWD", "WO"}
UPCOMING = {"NS", "TBD"}
POSITIONS = {"Goalkeeper": "G", "Defender": "D", "Midfielder": "M", "Attacker": "F"}
KEEP_BOOKMAKERS = {"bet365": "b365", "pinnacle": "pinnacle"}


def _check_errors(data: dict) -> None:
    errors = data.get("errors")
    if errors:
        msg = "; ".join(f"{k}: {v}" for k, v in errors.items()) if isinstance(errors, dict) else str(errors)
        raise ApiError(f"api_football: {msg}")


def parse_fixture(item: dict, comp: Competition) -> MatchRecord:
    fx = item["fixture"]
    when = datetime.fromisoformat(fx["date"])
    short = (fx.get("status") or {}).get("short", "")
    ft = ((item.get("score") or {}).get("fulltime") or {})
    hg, ag = ft.get("home"), ft.get("away")
    if hg is None:
        hg, ag = (item.get("goals") or {}).get("home"), (item.get("goals") or {}).get("away")
    done = short in PLAYED and hg is not None and ag is not None
    league = item.get("league") or {}
    return MatchRecord(
        competition=comp.code, season=int(league.get("season") or 0), utc_date=when,
        home=item["teams"]["home"]["name"], away=item["teams"]["away"]["name"],
        status=FINISHED if done else (SCHEDULED if short in UPCOMING else short),
        home_goals=int(hg) if done else None, away_goals=int(ag) if done else None,
        source="api_football", source_id=str(fx["id"]), round=str(league.get("round") or ""))


def parse_odds_response(data: dict) -> list:
    per_bm: dict[str, dict[tuple[str, str], float]] = {}
    for resp in data.get("response", []):
        for bm in resp.get("bookmakers", []):
            name = str(bm.get("name", "")).lower()
            bm_key = KEEP_BOOKMAKERS.get(name, name)
            prices = per_bm.setdefault(bm_key, {})
            for bet in bm.get("bets", []):
                bname = bet.get("name")
                for v in bet.get("values", []):
                    val, odd = str(v.get("value")), v.get("odd")
                    try:
                        price = float(odd)
                    except (TypeError, ValueError):
                        continue
                    key = None
                    if bname == "Match Winner":
                        key = ("1X2", {"Home": "1", "Draw": "X", "Away": "2"}.get(val))
                    elif bname == "Double Chance":
                        key = ("DC", {"Home/Draw": "1X", "Home/Away": "12", "Draw/Away": "X2"}.get(val))
                    elif bname == "Goals Over/Under":
                        parts = val.split()
                        if len(parts) == 2 and parts[1] in ("1.5", "2.5", "3.5") and parts[0] in ("Over", "Under"):
                            key = (f"OU{parts[1]}", parts[0])
                    elif bname == "Both Teams Score":
                        key = ("BTTS", val if val in ("Yes", "No") else None)
                    if key and key[1]:
                        prices[key] = price
    return aggregate_quotes(per_bm, keep=KEEP_BOOKMAKERS.values())


class ApiFootball(Provider):
    name = "api_football"
    data_types = ("results", "fixtures", "odds", "injuries", "players")

    def __init__(self, config: Config, db: Database, client: ApiClient | None = None):
        super().__init__(config)
        key = config.api_key(self.name)
        pro = config.api_football_plan == "pro"
        self.client = client or ApiClient(
            self.name, config.get("providers.api_football.base_url", "https://v3.football.api-sports.io"), db,
            headers={"x-apisports-key": key or ""},
            requests_per_minute=300 if pro else int(config.get("providers.api_football.requests_per_minute", 10)),
            quota_limit=7500 if pro else int(config.get("providers.api_football.daily_limit", 100)),
            quota_period="day")

    def available(self) -> bool:
        return self.config.api_key(self.name) is not None

    def supports(self, data_type: str, comp: Competition, season: int) -> bool:
        if not super().supports(data_type, comp, season):
            return False
        if self.config.api_football_plan == "pro":
            return True
        return season in set(self.config.get("providers.api_football.free_seasons", []))

    def _get(self, endpoint: str, params: dict, ttl: float | None) -> dict:
        data = self.client.get(endpoint, params, ttl_hours=ttl)
        _check_errors(data)
        return data

    def _paged(self, endpoint: str, params: dict, ttl: float | None, max_pages: int = 60) -> list[dict]:
        out: list[dict] = []
        page = 1
        while page <= max_pages:
            data = self._get(endpoint, {**params, "page": page} if page > 1 else params, ttl)
            out.extend(data.get("response", []))
            total = int((data.get("paging") or {}).get("total", 1) or 1)
            if page >= total:
                break
            page += 1
        return out

    def get_results(self, comp: Competition, season: int) -> list[MatchRecord]:
        ttl = None if season < self.config.current_season() else float(
            self.config.get("cache_ttl_hours.results_current", 6))
        data = self._get("fixtures", {"league": comp.source_id(self.name), "season": season}, ttl)
        recs = [parse_fixture(i, comp) for i in data.get("response", [])]
        return [r for r in recs if r.is_finished]

    def get_fixtures(self, comp: Competition, date_from: date, date_to: date) -> list[MatchRecord]:
        season = self.config.season_of(date_from)
        data = self._get("fixtures", {"league": comp.source_id(self.name), "season": season,
                                      "from": date_from.isoformat(), "to": date_to.isoformat()},
                         float(self.config.get("cache_ttl_hours.fixtures", 12)))
        recs = [parse_fixture(i, comp) for i in data.get("response", [])]
        return [r for r in recs if r.status == SCHEDULED]

    def get_odds(self, comp: Competition, fixtures: list[MatchRecord]) -> list[MatchRecord]:
        out = []
        ttl = float(self.config.get("cache_ttl_hours.odds", 1))
        for f in fixtures:
            if f.source != self.name or not f.source_id:
                continue
            data = self._get("odds", {"fixture": f.source_id}, ttl)
            quotes = parse_odds_response(data)
            if quotes:
                out.append(MatchRecord(f.competition, f.season, f.utc_date, f.home, f.away, f.status,
                                       source=self.name, source_id=f.source_id, odds=quotes))
        return out

    def get_injuries(self, comp: Competition, fixture: MatchRecord) -> list[InjuryRecord]:
        if fixture.source != self.name or not fixture.source_id:
            return []
        data = self._get("injuries", {"fixture": fixture.source_id},
                         float(self.config.get("cache_ttl_hours.injuries", 6)))
        out = []
        for item in data.get("response", []):
            p = item.get("player") or {}
            out.append(InjuryRecord(team=(item.get("team") or {}).get("name", ""), player_id=str(p.get("id")),
                                    player_name=p.get("name", ""), status=p.get("type", "Missing Fixture"),
                                    reason=p.get("reason") or ""))
        return out

    def get_player_stats(self, comp: Competition, season: int) -> list[PlayerStat]:
        items = self._paged("players", {"league": comp.source_id(self.name), "season": season},
                            float(self.config.get("cache_ttl_hours.players", 72)))
        out = []
        league_id = comp.source_id(self.name)
        for it in items:
            p = it.get("player") or {}
            for st in it.get("statistics", []):
                if (st.get("league") or {}).get("id") not in (None, league_id):
                    continue
                games, goals = st.get("games") or {}, st.get("goals") or {}
                out.append(PlayerStat(
                    team=(st.get("team") or {}).get("name", ""), player_id=str(p.get("id")),
                    player_name=p.get("name", ""), position=POSITIONS.get(games.get("position") or "", "M"),
                    minutes=int(games.get("minutes") or 0), goals=int(goals.get("total") or 0),
                    assists=int(goals.get("assists") or 0), appearances=int(games.get("appearences") or 0)))
        return out
