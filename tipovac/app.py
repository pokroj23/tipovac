"""Hlavní služba predikcí – sdílí ji CLI (predict.py) i případný web (Streamlit)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from .betting.reasoning import TeamContext, build_context, explain
from .betting.selection import Tip, select_tips
from .config import Config
from .data_service import DataService
from .db import Database
from .features.absences import AbsenceEffect, absence_effect
from .model.ensemble import MatchPrediction
from .model.predictor import Predictor
from .providers.registry import ProviderRegistry
from .records import SCHEDULED

log = logging.getLogger(__name__)


@dataclass
class MatchResult:
    match_key: str
    competition: str
    utc_date: pd.Timestamp
    home: str
    away: str
    prediction: MatchPrediction
    tips: list[Tip]
    ctx_home: TeamContext
    ctx_away: TeamContext
    has_odds: bool


@dataclass
class PredictionRun:
    generated: datetime
    competitions: list[str]
    days: int
    matches: list[MatchResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)

    @property
    def tips(self) -> list[Tip]:
        return sorted((t for m in self.matches for t in m.tips), key=lambda t: t.value, reverse=True)


def run_predictions(config: Config, db: Database, comp_codes: list[str], days: int = 3,
                    update: bool = True, now: datetime | None = None,
                    registry: ProviderRegistry | None = None) -> PredictionRun:
    now = now or datetime.now(timezone.utc)
    today = now.date()
    registry = registry or ProviderRegistry(config, db)
    run = PredictionRun(now, comp_codes, days, sources=registry.status())
    svc = DataService(config, db, registry)
    if update:
        svc.ensure_for_prediction(comp_codes, days, today)
        run.warnings.extend(svc.report.warnings)

    upcoming = db.matches_df(comp_codes, date_from=now - timedelta(hours=2),
                             date_to=datetime.combine(today + timedelta(days=days), datetime.max.time(),
                                                      tzinfo=timezone.utc))
    upcoming = upcoming[upcoming["status"] == SCHEDULED]
    if upcoming.empty:
        run.warnings.append("V zadaném období nejsou žádné zápasy (nebo pro ně není dostupný zdroj rozpisu).")
        return run

    history = db.matches_df(finished_only=True)
    team_country = {r["name"]: r["country"] for r in db.all_teams()}
    predictor = Predictor(config, team_country).fit(history, now)
    abs_cfg = config.section("absences")
    form_cfg = config.section("form")
    windows = tuple(form_cfg.get("windows", [5, 10]))
    decay = float(form_cfg.get("decay", 0.85))
    tips_cfg = config.section("tips")
    odds_all = db.odds_df(upcoming["match_key"].tolist())

    for r in upcoming.itertuples(index=False):
        comp = config.competition(r.competition)
        season = int(r.season)
        injuries_known = bool(registry.candidates("injuries", comp, season)) and abs_cfg.get("enabled", True)

        def effect(team_id: int) -> AbsenceEffect:
            if not injuries_known:
                return AbsenceEffect()
            return absence_effect(db.injuries_for(r.match_key, team_id), db.player_stats_for(team_id, season),
                                  abs_cfg)
        ah, aa = effect(int(r.home_id)), effect(int(r.away_id))
        pred = predictor.predict(r.competition, r.home, r.away, ah, aa)

        def league_of(team: str) -> str | None:
            if not comp.is_cup:
                return comp.code
            return predictor.league_of_country.get(team_country.get(team))
        ctx_h = build_context(history, r.home, now, season, league_of(r.home), pred.comp.elo_home, decay, windows)
        ctx_a = build_context(history, r.away, now, season, league_of(r.away), pred.comp.elo_away, decay, windows)

        odds = odds_all[odds_all["match_key"] == r.match_key]
        tips = select_tips(r.match_key, r.competition, r.utc_date, r.home, r.away, pred.markets, odds, tips_cfg)
        for t in tips:
            t.reasoning = explain(t.market, ctx_h, ctx_a, pred.comp.elo_diff, ah, aa, (pred.xg_home, pred.xg_away))
        run.matches.append(MatchResult(r.match_key, r.competition, r.utc_date, r.home, r.away, pred, tips,
                                       ctx_h, ctx_a, not odds.empty))
    no_odds = sum(not m.has_odds for m in run.matches)
    if no_odds:
        run.warnings.append(f"{no_odds} zápasů nemá kurzy – zobrazují se jen pravděpodobnosti, bez tipů.")
    return run


def parse_competitions(text: str, config: Config) -> list[str]:
    if not text or text.upper() == "ALL":
        return list(config.competitions)
    return [config.competition(c.strip()).code for c in text.split(",") if c.strip()]


def local_time(ts: pd.Timestamp, tz: str) -> str:
    t = pd.Timestamp(ts).tz_convert(tz)
    return f"{['po', 'út', 'st', 'čt', 'pá', 'so', 'ne'][t.weekday()]} {t.strftime('%d.%m. %H:%M')}"


