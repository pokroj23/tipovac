"""Orchestrace stahování dat: zdroje → mapování týmů → SQLite."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

from .config import Competition, Config
from .db import Database
from .providers.registry import ProviderRegistry
from .records import MatchRecord
from .teams import TeamResolver

log = logging.getLogger(__name__)


@dataclass
class Fixture:
    match_key: str
    home_id: int
    away_id: int
    record: MatchRecord


@dataclass
class UpdateReport:
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def info(self, msg: str) -> None:
        log.info(msg)
        self.messages.append(msg)

    def warn(self, msg: str) -> None:
        log.warning(msg)
        self.warnings.append(msg)


class DataService:
    def __init__(self, config: Config, db: Database, registry: ProviderRegistry | None = None,
                 resolver: TeamResolver | None = None):
        self.config = config
        self.db = db
        self.registry = registry or ProviderRegistry(config, db)
        self.resolver = resolver or TeamResolver(db)
        self.report = UpdateReport()

    # --- ukládání ---------------------------------------------------------------
    def _team(self, name: str, comp: Competition, create: bool = True) -> int | None:
        country = comp.country if not comp.is_cup else None
        return self.resolver.resolve(name, comp.code, country, create=create)

    def store(self, rec: MatchRecord, comp: Competition) -> Fixture:
        home_id = self._team(rec.home, comp)
        away_id = self._team(rec.away, comp)
        assert home_id is not None and away_id is not None
        key = self.db.upsert_match(
            competition=comp.code, season=rec.season, utc_date=rec.utc_date, home_id=home_id,
            away_id=away_id, status=rec.status, home_goals=rec.home_goals, away_goals=rec.away_goals,
            round=rec.round, source=rec.source, source_id=rec.source_id)
        if rec.odds:
            self.db.upsert_odds(key, rec.odds, rec.source)
        return Fixture(key, home_id, away_id, rec)

    # --- výsledky -------------------------------------------------------------
    def seasons_to_load(self, today: date | None = None) -> list[int]:
        cur = self.config.current_season(today)
        n = int(self.config.get("history_seasons", 2))
        return list(range(cur - n, cur + 1))

    def update_results(self, comp: Competition, seasons: list[int]) -> int:
        total = 0
        for season in seasons:
            providers = self.registry.candidates("results", comp, season)
            if not providers:
                self.report.warn(f"{comp.code} {season}: žádný dostupný zdroj výsledků "
                                 f"(chybí klíč nebo to free plán nepokrývá).")
                continue
            for p in providers:
                try:
                    recs = p.get_results(comp, season)
                except Exception as exc:  # noqa: BLE001 – zkusíme další zdroj
                    self.report.warn(f"{comp.code} {season}: {p.name} selhal: {exc}")
                    continue
                if not recs:
                    continue
                for r in recs:
                    self.store(r, comp)
                self.db.commit()
                total += len(recs)
                self.report.info(f"{comp.code} {season}: {len(recs)} výsledků z {p.name}")
                break
        return total

    # --- rozpis ---------------------------------------------------------------
    def update_fixtures(self, comp: Competition, date_from: date, date_to: date) -> list[Fixture]:
        season = self.config.season_of(date_from)
        providers = self.registry.candidates("fixtures", comp, season)
        if not providers:
            self.report.warn(f"{comp.code}: žádný dostupný zdroj rozpisu zápasů pro sezónu {season}.")
            return []
        for p in providers:
            try:
                recs = p.get_fixtures(comp, date_from, date_to)
            except Exception as exc:  # noqa: BLE001
                self.report.warn(f"{comp.code}: rozpis z {p.name} selhal: {exc}")
                continue
            fixtures = [self.store(r, comp) for r in recs]
            self.db.commit()
            self.report.info(f"{comp.code}: {len(fixtures)} zápasů v rozpisu z {p.name}")
            return fixtures
        return []

    # --- kurzy ----------------------------------------------------------------
    def update_odds(self, comp: Competition, fixtures: list[Fixture]) -> int:
        if not fixtures:
            return 0
        have = set(self.db.odds_df([f.match_key for f in fixtures])["match_key"])
        missing = [f for f in fixtures if f.match_key not in have]
        season = self.config.season_of(fixtures[0].record.utc_date)
        matched = 0
        for p in self.registry.candidates("odds", comp, season):
            if not missing:
                break
            try:
                events = p.get_odds(comp, [f.record for f in missing])
            except Exception as exc:  # noqa: BLE001
                self.report.warn(f"{comp.code}: kurzy z {p.name} selhaly: {exc}")
                continue
            still = []
            for f in missing:
                ev = self._find_event(f, events, comp)
                if ev is not None and ev.odds:
                    self.db.upsert_odds(f.match_key, ev.odds, p.name)
                    matched += 1
                else:
                    still.append(f)
            self.db.commit()
            missing = still
        if missing:
            self.report.warn(f"{comp.code}: bez kurzů zůstalo {len(missing)} zápasů.")
        return matched

    def _find_event(self, f: Fixture, events: list[MatchRecord], comp: Competition) -> MatchRecord | None:
        for ev in events:
            if abs((ev.utc_date.date() - f.record.utc_date.date()).days) > 1:
                continue
            h = self._team(ev.home, comp, create=False)
            a = self._team(ev.away, comp, create=False)
            if h == f.home_id and a == f.away_id:
                return ev
        return None

    # --- absence --------------------------------------------------------------
    def update_injuries(self, comp: Competition, fixtures: list[Fixture]) -> int:
        n = 0
        for f in fixtures:
            for p in self.registry.candidates("injuries", comp, f.record.season):
                try:
                    injuries = p.get_injuries(comp, f.record)
                except Exception as exc:  # noqa: BLE001
                    self.report.warn(f"{comp.code}: absence z {p.name} selhaly: {exc}")
                    continue
                by_team: dict[int, list] = {f.home_id: [], f.away_id: []}
                for inj in injuries:
                    tid = self._team(inj.team, comp, create=False)
                    if tid in by_team:
                        by_team[tid].append(inj)
                for tid, items in by_team.items():
                    self.db.replace_injuries(f.match_key, tid, items)
                    n += len(items)
                break
        return n

    def update_player_stats(self, comp: Competition, season: int) -> int:
        for p in self.registry.candidates("players", comp, season):
            try:
                stats = p.get_player_stats(comp, season)
            except Exception as exc:  # noqa: BLE001
                self.report.warn(f"{comp.code}: statistiky hráčů z {p.name} selhaly: {exc}")
                continue
            by_team: dict[int, list] = {}
            for s in stats:
                tid = self._team(s.team, comp, create=False)
                if tid is not None:
                    by_team.setdefault(tid, []).append(s)
            for tid, items in by_team.items():
                self.db.replace_player_stats(tid, season, items)
            self.report.info(f"{comp.code} {season}: statistiky {len(stats)} hráčů z {p.name}")
            return len(stats)
        return 0

    # --- vše pro predikci -----------------------------------------------------
    def ensure_for_prediction(self, comp_codes: list[str], days: int,
                              today: date | None = None) -> list[tuple[Competition, list[Fixture]]]:
        today = today or date.today()
        comps = [self.config.competition(c) for c in comp_codes]
        history_comps: dict[str, Competition] = {}
        for c in comps:
            history_comps[c.code] = c
            if c.is_cup:  # pro poháry potřebujeme i domácí ligy (síla týmů, Elo)
                for lg in self.config.leagues():
                    history_comps[lg.code] = lg
        seasons = self.seasons_to_load(today)
        for c in history_comps.values():
            self.update_results(c, seasons)
        out = []
        cur = self.config.current_season(today)
        for c in comps:
            fixtures = self.update_fixtures(c, today, today + timedelta(days=days))
            self.update_odds(c, fixtures)
            if self.config.get("absences.enabled", True) and fixtures:
                if self.update_injuries(c, fixtures):
                    leagues = [c] if not c.is_cup else self.config.leagues()
                    for lg in leagues:
                        self.update_player_stats(lg, cur)
            out.append((c, fixtures))
        return out
