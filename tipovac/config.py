"""Načtení konfigurace (config.yaml) a API klíčů (.env)."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_KEYS = {
    "football_data_org": "FOOTBALL_DATA_ORG_KEY",
    "api_football": "API_FOOTBALL_KEY",
    "odds_api": "ODDS_API_KEY",
}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Competition:
    code: str
    name: str
    type: str  # league | cup
    country: str | None
    ids: dict[str, Any] = field(default_factory=dict)

    @property
    def is_cup(self) -> bool:
        return self.type == "cup"

    def source_id(self, source: str) -> Any | None:
        return self.ids.get(source)


class Config:
    """Tenký obal nad slovníkem z YAML s pomocnými metodami."""

    def __init__(self, data: dict[str, Any], env: dict[str, str] | None = None,
                 root: Path = PROJECT_ROOT):
        self.data = data
        self.root = root
        self.env = env if env is not None else {}
        self.competitions: dict[str, Competition] = {}
        for code, c in (data.get("competitions") or {}).items():
            if c.get("type") not in ("league", "cup"):
                raise ConfigError(f"Soutěž {code}: type musí být 'league' nebo 'cup'")
            self.competitions[code] = Competition(
                code=code, name=c.get("name", code), type=c["type"],
                country=c.get("country"), ids=dict(c.get("ids") or {}))
        if not self.competitions:
            raise ConfigError("V konfiguraci nejsou žádné soutěže (competitions).")

    # --- obecný přístup -------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        return dict(self.data.get(name) or {})

    def with_overrides(self, overrides: dict[str, Any]) -> "Config":
        """Kopie konfigurace s přepsanými hodnotami (klíče s tečkou: 'tips.min_odds')."""
        data = copy.deepcopy(self.data)
        for dotted, value in overrides.items():
            node = data
            parts = dotted.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
        return Config(data, self.env, self.root)

    # --- soutěže --------------------------------------------------------
    def competition(self, code: str) -> Competition:
        key = code.upper()
        if key not in self.competitions:
            known = ", ".join(self.competitions)
            raise ConfigError(f"Neznámá soutěž '{code}'. Dostupné: {known}")
        return self.competitions[key]

    def leagues(self) -> list[Competition]:
        return [c for c in self.competitions.values() if not c.is_cup]

    def cups(self) -> list[Competition]:
        return [c for c in self.competitions.values() if c.is_cup]

    # --- klíče a plány --------------------------------------------------
    def api_key(self, source: str) -> str | None:
        var = ENV_KEYS.get(source)
        if not var:
            return None
        value = (self.env.get(var) or "").strip()
        return value or None

    @property
    def api_football_plan(self) -> str:
        plan = (self.env.get("API_FOOTBALL_PLAN") or "free").strip().lower()
        return plan if plan in ("free", "pro") else "free"

    # --- cesty ------------------------------------------------------------
    def path(self, key: str, default: str) -> Path:
        p = Path(self.data.get(key) or default)
        return p if p.is_absolute() else self.root / p

    @property
    def db_path(self) -> Path:
        return self.path("database", "data/tipovac.sqlite")

    # --- sezóny -----------------------------------------------------------
    def season_of(self, d: date | datetime) -> int:
        start_month = int(self.data.get("season_start_month", 7))
        return d.year if d.month >= start_month else d.year - 1

    def current_season(self, today: date | None = None) -> int:
        return self.season_of(today or date.today())


def load_config(path: str | Path | None = None, env_file: str | Path | None = None) -> Config:
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    if not cfg_path.exists():
        raise ConfigError(f"Konfigurační soubor nenalezen: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    env = {v: os.environ.get(v, "") for v in list(ENV_KEYS.values()) + ["API_FOOTBALL_PLAN"]}
    return Config(data, env, cfg_path.resolve().parent)
