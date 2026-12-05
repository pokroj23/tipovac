"""Testy datové vrstvy: config, SQLite, HTTP cache, mapování týmů, providery, DataService."""
from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
import requests
import responses

from tipovac.config import Config, ConfigError
from tipovac.data_service import DataService
from tipovac.db import Database
from tipovac.http import ApiClient, ApiError, QuotaExceeded
from tipovac.providers.api_football import ApiFootball, parse_fixture, parse_odds_response
from tipovac.providers.base import Provider
from tipovac.providers.football_data_couk import FootballDataCoUk, parse_date, season_code
from tipovac.providers.football_data_org import FootballDataOrg
from tipovac.providers.odds_api import OddsApi, parse_events
from tipovac.providers.registry import ProviderRegistry
from tipovac.records import FINISHED, SCHEDULED, MatchRecord, OddsQuote
from tipovac.teams import TeamResolver, normalize


# --- config ------------------------------------------------------------------------
def test_config_competitions_and_seasons(config):
    assert {"PL", "LL", "SA", "BL", "L1", "CZ", "CL", "EL", "ECL"} <= set(config.competitions)
    assert config.competition("cl").is_cup
    assert not config.competition("CZ").is_cup
    assert config.season_of(date(2026, 12, 4)) == 2026
    assert config.season_of(date(2026, 3, 1)) == 2025
    with pytest.raises(ConfigError):
        config.competition("XXX")


def test_config_keys_only_from_env(raw_config):
    cfg = Config(raw_config, env={"API_FOOTBALL_KEY": "  secret ", "API_FOOTBALL_PLAN": "PRO"})
    assert cfg.api_key("api_football") == "secret"
    assert cfg.api_key("odds_api") is None
    assert cfg.api_football_plan == "pro"


def test_config_overrides(config):
    c2 = config.with_overrides({"tips.min_odds": 2.0})
    assert c2.get("tips.min_odds") == 2.0
    assert config.get("tips.min_odds") == 1.5


def test_config_rejects_bad_type(raw_config):
    raw_config["competitions"]["PL"]["type"] = "tournament"
    with pytest.raises(ConfigError):
        Config(raw_config)


# --- HTTP cache, rate limit, kvóty -----------------------------------------------------
@responses.activate
def test_http_cache_avoids_second_call(db):
    responses.get("https://api.test/x", json={"a": 1})
    c = ApiClient("t", "https://api.test", db, sleep=lambda s: None)
    assert c.get("x", {"p": 1}) == {"a": 1}
    assert c.get("x", {"p": 1}) == {"a": 1}
    assert len(responses.calls) == 1
    c.get("x", {"p": 2})
    assert len(responses.calls) == 2


@responses.activate
def test_http_secret_not_in_cache(db):
    responses.get("https://api.test/x", json=[1])
    c = ApiClient("t", "https://api.test", db, secret_params={"apiKey": "TOPSECRET"})
    c.get("x", {"q": 1})
    assert "apiKey=TOPSECRET" in responses.calls[0].request.url
    dump = "".join(str(tuple(r)) for r in db.conn.execute("SELECT * FROM api_cache"))
    assert "TOPSECRET" not in dump


@responses.activate
def test_http_quota_enforced(db):
    responses.get("https://api.test/x", json={})
    c = ApiClient("t", "https://api.test", db, quota_limit=2)
    c.get("x", {"i": 1}, ttl_hours=0)
    c.get("x", {"i": 2}, ttl_hours=0)
    with pytest.raises(QuotaExceeded):
        c.get("x", {"i": 3}, ttl_hours=0)


@responses.activate
def test_http_rate_limit_sleeps(db):
    responses.get("https://api.test/x", json={})
    slept = []
    t = [0.0]
    c = ApiClient("t", "https://api.test", db, requests_per_minute=2,
                  sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)), clock=lambda: t[0])
    for i in range(3):
        c.get("x", {"i": i}, ttl_hours=0)
    assert slept and slept[0] > 59


@responses.activate
def test_http_error_raises(db):
    responses.get("https://api.test/x", status=403, body="forbidden")
    c = ApiClient("t", "https://api.test", db)
    with pytest.raises(ApiError):
        c.get("x")


# --- mapování týmů ------------------------------------------------------------------
def test_normalize():
    assert normalize("1. FC Köln") == "koln"
    assert normalize("FC Bayern München") == "bayern munchen"
    assert normalize("Brighton & Hove Albion FC") == "brighton and hove albion"


def test_resolver_aliases_and_fuzzy(db):
    r = TeamResolver(db, alias_groups=[["Man United", "Manchester United FC"], ["Paris SG", "Paris Saint-Germain"],
                                       ["Paris FC"]])
    mu = r.resolve("Man United", "PL")
    assert r.resolve("Manchester United FC", "PL") == mu
    db.upsert_match(competition="PL", season=2025, utc_date=datetime(2025, 8, 1, tzinfo=timezone.utc),
                    home_id=mu, away_id=r.resolve("Dortmund", "BL"), status=SCHEDULED,
                    home_goals=None, away_goals=None)
    psg = r.resolve("Paris SG", "L1")
    pfc = r.resolve("Paris FC", "L1")
    assert psg != pfc
    assert r.resolve("Paris Saint-Germain", "L1") == psg
    # fuzzy: plný název vs. zkrácený
    assert r.resolve("Borussia Dortmund", None) == r.resolve("Dortmund", "BL")


def test_resolver_no_create(db):
    r = TeamResolver(db, alias_groups=[])
    assert r.resolve("Unknown FC", "PL", create=False) is None


# --- providery --------------------------------------------------------------------------
COUK_CSV = (
    "﻿Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A,AvgH,AvgD,AvgA,"
    "Avg>2.5,Avg<2.5,AvgCH,AvgCD,AvgCA,AvgC>2.5,AvgC<2.5\n"
    "E0,15/08/2025,20:00,Liverpool,Bournemouth,4,2,H,1.3,6,8.5,1.31,5.96,8.31,1.36,3.2,1.29,6.02,8.68,1.36,3.05\n"
    "E0,16/08/2025,12:30,Aston Villa,Newcastle,0,0,D,2.25,3.5,2.9,2.3,3.56,2.94,1.62,2.3,2.38,3.41,2.93,1.75,2.04\n"
)


def test_couk_helpers():
    assert season_code(2025) == "2526"
    assert season_code(1999) == "9900"
    d = parse_date("15/08/2025", "20:00")
    assert d == datetime(2025, 8, 15, 19, 0, tzinfo=timezone.utc)  # BST = UTC+1


@responses.activate
def test_couk_results_with_odds(config, db):
    responses.get("https://www.football-data.co.uk/mmz4281/2526/E0.csv", body=COUK_CSV)
    p = FootballDataCoUk(config, db)
    recs = p.get_results(config.competition("PL"), 2025)
    assert len(recs) == 2 and recs[0].home_goals == 4 and recs[0].status == FINISHED
    q = {(o.market, o.selection, o.bookmaker, o.is_closing): o.price for o in recs[0].odds}
    assert q[("1X2", "1", "avg", False)] == 1.31
    assert q[("1X2", "1", "avg", True)] == 1.29
    assert q[("OU2.5", "Over", "avg", True)] == 1.36
    assert q[("1X2", "2", "b365", False)] == 8.5


@responses.activate
def test_football_data_org_parsing(raw_config, db):
    cfg = Config(raw_config, env={"FOOTBALL_DATA_ORG_KEY": "k"})
    responses.get("https://api.football-data.org/v4/competitions/CL/matches", json={"matches": [
        {"id": 1, "utcDate": "2024-10-01T19:00:00Z", "status": "FINISHED", "matchday": 2,
         "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Paris Saint-Germain FC"},
         "score": {"duration": "REGULAR", "fullTime": {"home": 2, "away": 0}}},
        {"id": 2, "utcDate": "2024-10-02T19:00:00Z", "status": "FINISHED",
         "homeTeam": {"name": "A"}, "awayTeam": {"name": "B"},
         "score": {"duration": "EXTRA_TIME", "fullTime": {"home": 3, "away": 2},
                   "regularTime": {"home": 1, "away": 1}}},
        {"id": 3, "utcDate": "2024-12-01T19:00:00Z", "status": "TIMED",
         "homeTeam": {"name": "A"}, "awayTeam": {"name": "B"}, "score": {"fullTime": {}}},
    ]})
    p = FootballDataOrg(cfg, db)
    recs = p.get_results(cfg.competition("CL"), 2024)
    assert [r.home_goals for r in recs] == [2, 1]  # prodloužení se nepočítá
    assert responses.calls[0].request.headers["X-Auth-Token"] == "k"


def test_api_football_parsing():
    from tipovac.config import Competition
    comp = Competition("CZ", "Chance Liga", "league", "CZE", {"api_football": 345})
    item = {"fixture": {"id": 99, "date": "2024-08-10T16:00:00+00:00", "status": {"short": "FT"}},
            "league": {"id": 345, "season": 2024, "round": "Regular Season - 3"},
            "teams": {"home": {"name": "Sparta Praha"}, "away": {"name": "Slavia Praha"}},
            "goals": {"home": 2, "away": 1}, "score": {"fulltime": {"home": 2, "away": 1}}}
    rec = parse_fixture(item, comp)
    assert rec.is_finished and rec.home_goals == 2 and rec.season == 2024
    odds = parse_odds_response({"response": [{"bookmakers": [
        {"name": "Bet365", "bets": [
            {"name": "Match Winner", "values": [{"value": "Home", "odd": "2.10"}, {"value": "Draw", "odd": "3.40"},
                                                {"value": "Away", "odd": "3.30"}]},
            {"name": "Both Teams Score", "values": [{"value": "Yes", "odd": "1.70"}]},
            {"name": "Goals Over/Under", "values": [{"value": "Over 2.5", "odd": "1.85"},
                                                    {"value": "Over 4.5", "odd": "5.0"}]},
            {"name": "Double Chance", "values": [{"value": "Home/Draw", "odd": "1.30"}]}]},
        {"name": "Other", "bets": [
            {"name": "Match Winner", "values": [{"value": "Home", "odd": "2.30"}]}]}]}]})
    q = {(o.market, o.selection, o.bookmaker): o.price for o in odds}
    assert q[("1X2", "1", "max")] == 2.30
    assert q[("1X2", "1", "avg")] == pytest.approx(2.2)
    assert q[("1X2", "1", "b365")] == 2.10
    assert q[("BTTS", "Yes", "avg")] == 1.70
    assert q[("DC", "1X", "avg")] == 1.30
    assert ("OU4.5", "Over", "avg") not in q


def test_api_football_free_plan_seasons(raw_config, db):
    cfg = Config(raw_config, env={"API_FOOTBALL_KEY": "k", "API_FOOTBALL_PLAN": "free"})
    p = ApiFootball(cfg, db)
    cz = cfg.competition("CZ")
    assert p.supports("results", cz, 2023)
    assert not p.supports("results", cz, 2026)
    pro = ApiFootball(Config(raw_config, env={"API_FOOTBALL_KEY": "k", "API_FOOTBALL_PLAN": "pro"}), db)
    assert pro.supports("injuries", cz, 2026)
    assert not ApiFootball(Config(raw_config, env={}), db).supports("results", cz, 2023)


@responses.activate
def test_api_football_plan_error(raw_config, db):
    cfg = Config(raw_config, env={"API_FOOTBALL_KEY": "k"})
    responses.get("https://v3.football.api-sports.io/fixtures",
                  json={"errors": {"plan": "Free plans do not have access to this season"}, "response": []})
    with pytest.raises(ApiError, match="plan"):
        ApiFootball(cfg, db).get_results(cfg.competition("CZ"), 2023)


def test_odds_api_parsing(config):
    events = [{"id": "e1", "commence_time": "2026-12-05T15:00:00Z", "home_team": "Arsenal",
               "away_team": "Chelsea", "bookmakers": [
                   {"key": "pinnacle", "markets": [
                       {"key": "h2h", "outcomes": [{"name": "Arsenal", "price": 1.9}, {"name": "Chelsea", "price": 4.2},
                                                   {"name": "Draw", "price": 3.6}]},
                       {"key": "totals", "outcomes": [{"name": "Over", "price": 1.8, "point": 2.5},
                                                      {"name": "Under", "price": 2.0, "point": 2.5}]}]}]}]
    recs = parse_events(events, config.competition("PL"), config.season_of)
    q = {(o.market, o.selection, o.bookmaker): o.price for o in recs[0].odds}
    assert q[("1X2", "1", "pinnacle")] == 1.9
    assert q[("1X2", "X", "avg")] == 3.6
    assert q[("OU2.5", "Under", "max")] == 2.0


def test_registry_respects_keys_and_order(raw_config, db):
    cfg = Config(raw_config, env={})
    reg = ProviderRegistry(cfg, db)
    names = [p.name for p in reg.candidates("results", cfg.competition("PL"), 2025)]
    assert names == ["football_data_couk"]
    assert reg.candidates("results", cfg.competition("CZ"), 2025) == []
    cfg2 = Config(raw_config, env={"FOOTBALL_DATA_ORG_KEY": "k", "ODDS_API_KEY": "o"})
    reg2 = ProviderRegistry(cfg2, db)
    assert [p.name for p in reg2.candidates("odds", cfg2.competition("CL"), 2026)] == ["odds_api"]


# --- DataService -------------------------------------------------------------------------
class FakeProvider(Provider):
    name = "fake"
    data_types = ("results", "fixtures", "odds")

    def __init__(self, config, fail=False):
        super().__init__(config)
        self.fail = fail

    def supports(self, data_type, comp, season):
        return data_type in self.data_types

    def get_results(self, comp, season):
        if self.fail:
            raise RuntimeError("down")
        return [MatchRecord(comp.code, season, datetime(season, 9, 1, 15, tzinfo=timezone.utc), "Alpha FC", "Beta",
                            FINISHED, 2, 1, "fake", "1")]

    def get_fixtures(self, comp, date_from, date_to):
        return [MatchRecord(comp.code, 2026, datetime(2026, 12, 5, 15, tzinfo=timezone.utc), "Alpha", "Beta",
                            SCHEDULED, source="fake", source_id="2")]

    def get_odds(self, comp, fixtures):
        return [MatchRecord(comp.code, 2026, datetime(2026, 12, 5, 18, tzinfo=timezone.utc), "Alpha FC", "Beta",
                            odds=[OddsQuote("1X2", "1", 2.0, "avg")])]


def test_data_service_fallback_and_odds_matching(config, db):
    config.data["sources"] = {"results": ["bad", "fake"], "fixtures": ["fake"], "odds": ["fake"]}
    reg = ProviderRegistry(config, db, providers={"bad": FakeProvider(config, fail=True), "fake": FakeProvider(config)})
    svc = DataService(config, db, reg, TeamResolver(db, alias_groups=[]))
    pl = config.competition("PL")
    assert svc.update_results(pl, [2024, 2025]) == 2
    assert any("bad" in w or "selhal" in w for w in svc.report.warnings)
    fixtures = svc.update_fixtures(pl, date(2026, 12, 4), date(2026, 12, 7))
    assert len(fixtures) == 1
    assert svc.update_odds(pl, fixtures) == 1
    odds = db.odds_df([fixtures[0].match_key])
    assert odds.iloc[0]["price"] == 2.0
    df = db.matches_df(["PL"], finished_only=True)
    assert len(df) == 2 and set(df["home"]) == {"Alpha FC"}


def test_db_finished_not_overwritten(db):
    t1, t2 = db.add_team("A", "a"), db.add_team("B", "b")
    when = datetime(2025, 1, 1, tzinfo=timezone.utc)
    db.upsert_match(competition="PL", season=2024, utc_date=when, home_id=t1, away_id=t2, status=FINISHED,
                    home_goals=1, away_goals=0)
    db.upsert_match(competition="PL", season=2024, utc_date=when, home_id=t1, away_id=t2, status=SCHEDULED,
                    home_goals=None, away_goals=None)
    db.commit()
    df = db.matches_df(finished_only=True)
    assert len(df) == 1 and df.iloc[0]["home_goals"] == 1
