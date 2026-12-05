"""Sjednocení názvů týmů napříč zdroji (aliasy + fuzzy matching)."""
from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

import yaml
from rapidfuzz import fuzz

from .db import Database

log = logging.getLogger(__name__)

NOISE_TOKENS = {
    "fc", "afc", "cf", "sc", "ac", "as", "ssc", "ss", "sv", "tsg", "vfl", "vfb", "rcd", "rc", "cd",
    "ud", "sd", "ogc", "osc", "losc", "us", "bsc", "fk", "sk", "fsv", "ksv", "club", "de", "calcio",
    "1", "04", "05", "07", "1846", "1848", "1899", "1901", "1910", "98",
}
ALIASES_FILE = Path(__file__).with_name("team_aliases.yaml")


def normalize(name: str) -> str:
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = s.replace("&", " and ").replace("'", "").replace("’", "")
    s = re.sub(r"[.\-/,()]", " ", s)
    tokens = [t for t in s.split() if t not in NOISE_TOKENS]
    return " ".join(tokens) if tokens else s.strip()


def load_alias_groups(path: Path = ALIASES_FILE) -> list[list[str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return [list(map(str, g)) for g in data.get("groups", [])]


class TeamResolver:
    def __init__(self, db: Database, alias_groups: list[list[str]] | None = None,
                 league_threshold: float = 80.0, global_threshold: float = 90.0):
        self.db = db
        self.league_threshold = league_threshold
        self.global_threshold = global_threshold
        groups = load_alias_groups() if alias_groups is None else alias_groups
        self.group_of: dict[str, int] = {}
        self.groups: list[set[str]] = []
        for i, g in enumerate(groups):
            norms = {normalize(n) for n in g}
            self.groups.append(norms)
            for n in norms:
                self.group_of.setdefault(n, i)
        self._memo: dict[tuple[str, str | None], int] = {}
        self.created: list[str] = []

    def _same_group_conflict(self, a: str, b: str) -> bool:
        ga, gb = self.group_of.get(a), self.group_of.get(b)
        return ga is not None and gb is not None and ga != gb

    def resolve(self, name: str, competition: str | None = None, country: str | None = None,
                create: bool = True) -> int | None:
        memo_key = (name, competition)
        if memo_key in self._memo:
            return self._memo[memo_key]
        team_id = self._resolve(name, competition, create)
        if team_id is not None:
            if country:
                self.db.set_team_country(team_id, country)
            self._memo[memo_key] = team_id
        return team_id

    def _resolve(self, name: str, competition: str | None, create: bool) -> int | None:
        n = normalize(name)
        # 1) známý alias
        tid = self.db.team_by_alias(n)
        if tid is not None:
            return tid
        # 2) stejný normalizovaný název
        ids = self.db.teams_by_norm(n)
        if len(ids) == 1:
            self.db.add_alias(n, ids[0])
            return ids[0]
        # 3) skupina aliasů ze souboru
        g = self.group_of.get(n)
        if g is not None:
            for other in self.groups[g]:
                tid = self.db.team_by_alias(other)
                if tid is None:
                    found = self.db.teams_by_norm(other)
                    tid = found[0] if len(found) == 1 else None
                if tid is not None:
                    self.db.add_alias(n, tid)
                    return tid
        # 4) fuzzy matching mezi kandidáty
        tid = self._fuzzy(n, competition)
        if tid is not None:
            self.db.add_alias(n, tid)
            return tid
        if not create:
            return None
        # 5) nový tým
        tid = self.db.add_team(name, n)
        self.db.add_alias(n, tid)
        self.created.append(name)
        return tid

    def _fuzzy(self, n: str, competition: str | None) -> int | None:
        teams = {int(r["team_id"]): r for r in self.db.all_teams()}
        if not teams:
            return None
        cand_ids: list[int] = []
        threshold = self.global_threshold
        if competition:
            in_comp = self.db.team_ids_in_competition(competition)
            if in_comp:
                cand_ids, threshold = in_comp, self.league_threshold
        if not cand_ids:
            cand_ids = list(teams)
        scored = []
        for tid in cand_ids:
            row = teams.get(tid)
            if row is None or self._same_group_conflict(n, row["norm"]):
                continue
            s_set = fuzz.token_set_ratio(n, row["norm"])
            s_ratio = fuzz.ratio(n, row["norm"])
            if s_set >= 95 and min(len(n), len(row["norm"])) >= 4:
                # jeden název je podmnožinou druhého ("dortmund" vs "borussia dortmund")
                score = 0.85 * s_set + 0.15 * s_ratio
            else:
                score = max(s_ratio, fuzz.token_sort_ratio(n, row["norm"]))
            scored.append((score, s_ratio, tid))
        if not scored:
            return None
        scored.sort(reverse=True)
        best = scored[0]
        if best[0] < threshold:
            return None
        if len(scored) > 1 and scored[1][0] >= threshold and best[0] - scored[1][0] < 4:
            log.warning("Nejednoznačné mapování týmu '%s' – vytvářím nový (doplň alias).", n)
            return None
        return best[2]
