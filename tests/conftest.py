from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from tipovac.config import Config
from tipovac.db import Database

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def raw_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture
def config(raw_config, tmp_path) -> Config:
    raw_config["database"] = str(tmp_path / "test.sqlite")
    return Config(raw_config, env={}, root=tmp_path)


@pytest.fixture
def db() -> Database:
    d = Database(":memory:")
    yield d
    d.close()


def synthetic_league(n_teams: int = 10, rounds: int = 2, seed: int = 1, start: datetime | None = None,
                     competition: str = "PL", home_adv: float = 0.25) -> pd.DataFrame:
    """Dvoukolová (či víckolová) liga se známými silami týmů."""
    rng = np.random.default_rng(seed)
    start = start or datetime(2023, 8, 1, 15, tzinfo=timezone.utc)
    teams = [f"Team{i:02d}" for i in range(n_teams)]
    attack = np.linspace(0.4, -0.4, n_teams)
    defence = np.linspace(-0.3, 0.3, n_teams)
    rows = []
    day = 0
    for r in range(rounds):
        for i in range(n_teams):
            for j in range(n_teams):
                if i == j:
                    continue
                lam = np.exp(0.1 + home_adv + attack[i] + defence[j])
                mu = np.exp(0.1 + attack[j] + defence[i])
                rows.append({
                    "competition": competition, "season": 2023,
                    "utc_date": pd.Timestamp(start + timedelta(days=day)),
                    "home": teams[i], "away": teams[j],
                    "home_goals": int(rng.poisson(lam)), "away_goals": int(rng.poisson(mu)),
                })
                day += 1 if len(rows) % 5 == 0 else 0
    df = pd.DataFrame(rows)
    df["match_key"] = [f"m{i}" for i in range(len(df))]
    return df
