"""Lokální SQLite úložiště: zápasy, týmy, kurzy, absence, statistiky hráčů a HTTP cache."""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

from .records import FINISHED, InjuryRecord, OddsQuote, PlayerStat

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    team_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    norm TEXT NOT NULL,
    country TEXT
);
CREATE INDEX IF NOT EXISTS ix_teams_norm ON teams(norm);

CREATE TABLE IF NOT EXISTS team_aliases (
    alias_norm TEXT PRIMARY KEY,
    team_id INTEGER NOT NULL REFERENCES teams(team_id)
);

CREATE TABLE IF NOT EXISTS matches (
    match_key TEXT PRIMARY KEY,
    competition TEXT NOT NULL,
    season INTEGER NOT NULL,
    utc_date TEXT NOT NULL,
    home_id INTEGER NOT NULL REFERENCES teams(team_id),
    away_id INTEGER NOT NULL REFERENCES teams(team_id),
    home_goals INTEGER,
    away_goals INTEGER,
    status TEXT NOT NULL,
    round TEXT,
    source TEXT,
    source_id TEXT,
    updated_at REAL
);
CREATE INDEX IF NOT EXISTS ix_matches_comp ON matches(competition, season);
CREATE INDEX IF NOT EXISTS ix_matches_date ON matches(utc_date);

CREATE TABLE IF NOT EXISTS odds (
    match_key TEXT NOT NULL,
    market TEXT NOT NULL,
    selection TEXT NOT NULL,
    bookmaker TEXT NOT NULL,
    is_closing INTEGER NOT NULL DEFAULT 0,
    price REAL NOT NULL,
    source TEXT,
    fetched_at REAL,
    PRIMARY KEY (match_key, market, selection, bookmaker, is_closing)
);

CREATE TABLE IF NOT EXISTS injuries (
    match_key TEXT NOT NULL,
    team_id INTEGER NOT NULL,
    player_id TEXT NOT NULL,
    player_name TEXT,
    status TEXT,
    reason TEXT,
    fetched_at REAL,
    PRIMARY KEY (match_key, team_id, player_id)
);

CREATE TABLE IF NOT EXISTS player_stats (
    team_id INTEGER NOT NULL,
    season INTEGER NOT NULL,
    player_id TEXT NOT NULL,
    player_name TEXT,
    position TEXT,
    minutes INTEGER,
    goals INTEGER,
    assists INTEGER,
    appearances INTEGER,
    fetched_at REAL,
    PRIMARY KEY (team_id, season, player_id)
);

CREATE TABLE IF NOT EXISTS api_cache (
    cache_key TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    params TEXT,
    response TEXT NOT NULL,
    fetched_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS api_quota (
    source TEXT NOT NULL,
    period TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    remaining INTEGER,
    PRIMARY KEY (source, period)
);
"""


def iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_match_key(competition: str, utc_date: datetime, home_id: int, away_id: int) -> str:
    return f"{competition}:{iso(utc_date)[:10]}:{home_id}:{away_id}"


class Database:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # --- týmy ---------------------------------------------------------------
    def add_team(self, name: str, norm: str, country: str | None = None) -> int:
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO teams(name, norm, country) VALUES (?,?,?)", (name, norm, country))
        if cur.lastrowid and cur.rowcount:
            self.conn.commit()
            return int(cur.lastrowid)
        row = self.conn.execute("SELECT team_id FROM teams WHERE name=?", (name,)).fetchone()
        return int(row["team_id"])

    def set_team_country(self, team_id: int, country: str) -> None:
        self.conn.execute("UPDATE teams SET country=? WHERE team_id=? AND country IS NULL",
                          (country, team_id))
        self.conn.commit()

    def add_alias(self, alias_norm: str, team_id: int) -> None:
        self.conn.execute("INSERT OR IGNORE INTO team_aliases(alias_norm, team_id) VALUES (?,?)",
                          (alias_norm, team_id))
        self.conn.commit()

    def team_by_alias(self, alias_norm: str) -> int | None:
        row = self.conn.execute("SELECT team_id FROM team_aliases WHERE alias_norm=?",
                                (alias_norm,)).fetchone()
        return int(row["team_id"]) if row else None

    def teams_by_norm(self, norm: str) -> list[int]:
        return [int(r["team_id"]) for r in
                self.conn.execute("SELECT team_id FROM teams WHERE norm=?", (norm,))]

    def all_teams(self) -> list[sqlite3.Row]:
        return list(self.conn.execute("SELECT team_id, name, norm, country FROM teams"))

    def team_name(self, team_id: int) -> str:
        row = self.conn.execute("SELECT name FROM teams WHERE team_id=?", (team_id,)).fetchone()
        return row["name"] if row else str(team_id)

    def team_ids_in_competition(self, competition: str) -> list[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT home_id AS t FROM matches WHERE competition=? "
            "UNION SELECT DISTINCT away_id FROM matches WHERE competition=?",
            (competition, competition))
        return [int(r["t"]) for r in rows]

    def team_countries(self) -> dict[int, str | None]:
        return {int(r["team_id"]): r["country"] for r in self.all_teams()}

    # --- zápasy ---------------------------------------------------------------
    def upsert_match(self, *, competition: str, season: int, utc_date: datetime, home_id: int,
                     away_id: int, status: str, home_goals: int | None, away_goals: int | None,
                     round: str = "", source: str = "", source_id: str = "") -> str:
        key = make_match_key(competition, utc_date, home_id, away_id)
        existing = self.conn.execute("SELECT status FROM matches WHERE match_key=?", (key,)).fetchone()
        if existing and existing["status"] == FINISHED and status != FINISHED:
            # dohraný výsledek nepřepisujeme starším rozpisem z jiného zdroje
            return key
        self.conn.execute(
            """INSERT INTO matches(match_key, competition, season, utc_date, home_id, away_id,
                   home_goals, away_goals, status, round, source, source_id, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(match_key) DO UPDATE SET
                   utc_date=excluded.utc_date, home_goals=excluded.home_goals,
                   away_goals=excluded.away_goals, status=excluded.status,
                   round=COALESCE(NULLIF(excluded.round,''), matches.round),
                   source=excluded.source, source_id=excluded.source_id,
                   updated_at=excluded.updated_at""",
            (key, competition, season, iso(utc_date), home_id, away_id, home_goals, away_goals,
             status, round, source, source_id, time.time()))
        return key

    def commit(self) -> None:
        self.conn.commit()

    def matches_df(self, competitions: Iterable[str] | None = None, finished_only: bool = False,
                   date_from: datetime | None = None, date_to: datetime | None = None) -> pd.DataFrame:
        sql = ("SELECT m.*, th.name AS home, ta.name AS away FROM matches m "
               "JOIN teams th ON th.team_id=m.home_id JOIN teams ta ON ta.team_id=m.away_id WHERE 1=1")
        params: list = []
        comps = list(competitions) if competitions is not None else None
        if comps is not None:
            sql += f" AND m.competition IN ({','.join('?' * len(comps))})"
            params += comps
        if finished_only:
            sql += " AND m.status=? AND m.home_goals IS NOT NULL"
            params.append(FINISHED)
        if date_from is not None:
            sql += " AND m.utc_date >= ?"
            params.append(iso(date_from))
        if date_to is not None:
            sql += " AND m.utc_date <= ?"
            params.append(iso(date_to))
        sql += " ORDER BY m.utc_date, m.match_key"
        df = pd.read_sql_query(sql, self.conn, params=params)
        df["utc_date"] = pd.to_datetime(df["utc_date"], utc=True)
        return df

    # --- kurzy ---------------------------------------------------------------
    def upsert_odds(self, match_key: str, quotes: Iterable[OddsQuote], source: str = "") -> None:
        now = time.time()
        self.conn.executemany(
            """INSERT INTO odds(match_key, market, selection, bookmaker, is_closing, price, source, fetched_at)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(match_key, market, selection, bookmaker, is_closing)
               DO UPDATE SET price=excluded.price, source=excluded.source, fetched_at=excluded.fetched_at""",
            [(match_key, q.market, q.selection, q.bookmaker, int(q.is_closing), float(q.price), source, now)
             for q in quotes if q.price and q.price > 1.0])

    def odds_df(self, match_keys: Iterable[str] | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM odds"
        params: list = []
        if match_keys is not None:
            keys = list(match_keys)
            if not keys:
                return pd.DataFrame(columns=["match_key", "market", "selection", "bookmaker",
                                             "is_closing", "price"])
            sql += f" WHERE match_key IN ({','.join('?' * len(keys))})"
            params = keys
        return pd.read_sql_query(sql, self.conn, params=params)

    # --- absence a hráči -------------------------------------------------------
    def replace_injuries(self, match_key: str, team_id: int, injuries: Iterable[InjuryRecord]) -> None:
        self.conn.execute("DELETE FROM injuries WHERE match_key=? AND team_id=?", (match_key, team_id))
        now = time.time()
        self.conn.executemany(
            "INSERT OR REPLACE INTO injuries VALUES (?,?,?,?,?,?,?)",
            [(match_key, team_id, i.player_id, i.player_name, i.status, i.reason, now) for i in injuries])
        self.conn.commit()

    def injuries_for(self, match_key: str, team_id: int) -> list[InjuryRecord]:
        rows = self.conn.execute("SELECT * FROM injuries WHERE match_key=? AND team_id=?",
                                 (match_key, team_id))
        return [InjuryRecord(team=str(team_id), player_id=r["player_id"], player_name=r["player_name"],
                             status=r["status"], reason=r["reason"] or "") for r in rows]

    def replace_player_stats(self, team_id: int, season: int, stats: Iterable[PlayerStat]) -> None:
        self.conn.execute("DELETE FROM player_stats WHERE team_id=? AND season=?", (team_id, season))
        now = time.time()
        self.conn.executemany(
            "INSERT OR REPLACE INTO player_stats VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(team_id, season, s.player_id, s.player_name, s.position, s.minutes, s.goals, s.assists,
              s.appearances, now) for s in stats])
        self.conn.commit()

    def player_stats_for(self, team_id: int, season: int) -> list[PlayerStat]:
        rows = self.conn.execute("SELECT * FROM player_stats WHERE team_id=? AND season=?",
                                 (team_id, season))
        return [PlayerStat(team=str(team_id), player_id=r["player_id"], player_name=r["player_name"],
                           position=r["position"] or "", minutes=r["minutes"] or 0, goals=r["goals"] or 0,
                           assists=r["assists"] or 0, appearances=r["appearances"] or 0) for r in rows]

    def player_stats_age_hours(self, team_id: int, season: int) -> float | None:
        row = self.conn.execute("SELECT MAX(fetched_at) AS f FROM player_stats WHERE team_id=? AND season=?",
                                (team_id, season)).fetchone()
        return None if row["f"] is None else (time.time() - row["f"]) / 3600

    # --- HTTP cache a kvóty ---------------------------------------------------
    def cache_get(self, cache_key: str, max_age_s: float | None) -> object | None:
        row = self.conn.execute("SELECT response, fetched_at FROM api_cache WHERE cache_key=?",
                                (cache_key,)).fetchone()
        if not row:
            return None
        if max_age_s is not None and time.time() - row["fetched_at"] > max_age_s:
            return None
        return json.loads(row["response"])

    def cache_put(self, cache_key: str, source: str, endpoint: str, params: dict, response: object) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO api_cache VALUES (?,?,?,?,?,?)",
            (cache_key, source, endpoint, json.dumps(params, sort_keys=True),
             json.dumps(response), time.time()))
        self.conn.commit()

    def quota_used(self, source: str, period: str) -> int:
        row = self.conn.execute("SELECT used FROM api_quota WHERE source=? AND period=?",
                                (source, period)).fetchone()
        return int(row["used"]) if row else 0

    def quota_add(self, source: str, period: str, n: int = 1, remaining: int | None = None) -> None:
        self.conn.execute(
            """INSERT INTO api_quota(source, period, used, remaining) VALUES (?,?,?,?)
               ON CONFLICT(source, period) DO UPDATE SET used=used+excluded.used,
               remaining=COALESCE(excluded.remaining, api_quota.remaining)""",
            (source, period, n, remaining))
        self.conn.commit()

    def quota_remaining(self, source: str, period: str) -> int | None:
        row = self.conn.execute("SELECT remaining FROM api_quota WHERE source=? AND period=?",
                                (source, period)).fetchone()
        return None if not row or row["remaining"] is None else int(row["remaining"])
