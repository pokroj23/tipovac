"""Stažení / aktualizace dat do lokální SQLite cache.

Příklady:
    python update_data.py                     # všechny soutěže, aktuální + history_seasons
    python update_data.py --league PL,CL      # vybrané soutěže
    python update_data.py --seasons 2021-2025 # konkrétní sezóny (rok začátku)
"""
from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console

from tipovac.config import load_config
from tipovac.data_service import DataService
from tipovac.db import Database
from tipovac.providers.registry import ProviderRegistry


def parse_seasons(text: str | None) -> list[int] | None:
    if not text:
        return None
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def parse_leagues(text: str, config) -> list[str]:
    if text.upper() == "ALL":
        return list(config.competitions)
    return [config.competition(c.strip()).code for c in text.split(",") if c.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Aktualizace dat (výsledky, kurzy) do SQLite.")
    ap.add_argument("--league", default="ALL", help="Kódy soutěží oddělené čárkou, nebo ALL")
    ap.add_argument("--seasons", help="Např. 2023,2024 nebo 2021-2025")
    ap.add_argument("--config", help="Cesta ke config.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    console = Console()

    config = load_config(args.config)
    db = Database(config.db_path)
    registry = ProviderRegistry(config, db)
    for name, status in registry.status().items():
        console.print(f"[dim]{name}: {status}[/dim]")
    svc = DataService(config, db, registry)
    seasons = parse_seasons(args.seasons) or svc.seasons_to_load()
    for code in parse_leagues(args.league, config):
        n = svc.update_results(config.competition(code), seasons)
        console.print(f"{code}: {n} zápasů")
    for w in svc.report.warnings:
        console.print(f"[yellow]! {w}[/yellow]")
    if svc.resolver.created:
        console.print(f"[dim]Nově založeno týmů: {len(svc.resolver.created)}[/dim]")
    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
