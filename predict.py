"""Predikce nadcházejících zápasů a value tipy.

    python predict.py --league CL --days 3
    python predict.py --league PL,LL --days 7 --csv --html
    python predict.py --min-odds 1.8 --min-value 0.05
"""
from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console

from tipovac.app import parse_competitions, run_predictions
from tipovac.config import load_config
from tipovac.db import Database
from tipovac.output.console import print_run
from tipovac.output.export import write_csv, write_html


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Predikce fotbalových zápasů a value tipy.")
    ap.add_argument("--league", default="ALL", help="Kódy soutěží (PL, LL, SA, BL, L1, CZ, CL, EL, ECL) "
                                                     "oddělené čárkou, nebo ALL")
    ap.add_argument("--days", type=int, default=3, help="Počet dní dopředu (výchozí 3)")
    ap.add_argument("--min-odds", type=float, help="Minimální kurz (výchozí z configu, 1.5)")
    ap.add_argument("--min-value", type=float, help="Minimální value (výchozí z configu)")
    ap.add_argument("--csv", action="store_true", help="Uložit CSV do output/")
    ap.add_argument("--html", action="store_true", help="Uložit HTML report do output/")
    ap.add_argument("--no-update", action="store_true", help="Nestahovat data, použít jen lokální cache")
    ap.add_argument("--config", help="Cesta ke config.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.ERROR, format="%(levelname)s %(message)s")
    console = Console()

    config = load_config(args.config)
    overrides = {}
    if args.min_odds is not None:
        overrides["tips.min_odds"] = args.min_odds
    if args.min_value is not None:
        overrides["tips.min_value"] = args.min_value
    if overrides:
        config = config.with_overrides(overrides)
    try:
        comps = parse_competitions(args.league, config)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return 2

    db = Database(config.db_path)
    with console.status("Stahuji data a počítám predikce…"):
        run = run_predictions(config, db, comps, args.days, update=not args.no_update)
    tz = str(config.get("timezone", "Europe/Prague"))
    names = {c.code: c.name for c in config.competitions.values()}
    print_run(run, console, tz, names)

    out_dir = config.path("output_dir", "output")
    if args.csv:
        p1, p2 = write_csv(run, out_dir, tz)
        console.print(f"CSV: {p1}\n     {p2}")
    if args.html:
        path = write_html(run, out_dir, tz, names, config.section("tips"))
        console.print(f"HTML: {path}")
    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
