"""Walk-forward backtest modelu a uložení reportu.

    python backtest.py                     # podle sekce backtest v config.yaml
    python backtest.py --update            # nejdřív stáhne potřebné sezóny
    python backtest.py --fast              # bez ladění (jen hodnoty z configu)
"""
from __future__ import annotations

import argparse
import logging
import sys

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from tipovac.backtest.optimize import run_backtest
from tipovac.backtest.report import write_report
from tipovac.config import load_config
from tipovac.data_service import DataService
from tipovac.db import Database


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Walk-forward backtest.")
    ap.add_argument("--config")
    ap.add_argument("--update", action="store_true", help="Stáhnout data pro backtest")
    ap.add_argument("--fast", action="store_true", help="Bez gridu – jen parametry z configu")
    ap.add_argument("--league", help="Přepsat backtest.competitions (např. PL,LL)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    console = Console()
    config = load_config(args.config)
    if args.league:
        config = config.with_overrides({"backtest.competitions": [c.strip().upper() for c in args.league.split(",")]})
    if args.fast:
        config = config.with_overrides({"backtest.grid": {}})
    db = Database(config.db_path)
    bt = config.section("backtest")

    if args.update:
        svc = DataService(config, db)
        seasons = sorted(set(bt.get("warmup_seasons", [])) | {bt["tune_season"]} | set(bt["test_seasons"]))
        for code in bt["competitions"]:
            n = svc.update_results(config.competition(code), seasons)
            console.print(f"{code}: {n} zápasů")
        for w in svc.report.warnings:
            console.print(f"[yellow]! {w}[/yellow]")

    with Progress(TextColumn("{task.description}"), BarColumn(), TextColumn("{task.completed}/{task.total} týdnů"),
                  TimeElapsedColumn(), console=console) as progress:
        task = progress.add_task("walk-forward", total=1)

        def cb(label, done, total):
            progress.update(task, description=f"walk-forward {label}", completed=done, total=total)
        result = run_backtest(config, db, cb)

    console.print(f"\n[b]Nejlepší parametry[/b] (ladění {result.tune_season}): "
                  f"ξ={result.best['dc_xi']}, váha DC={result.best['ensemble_weight_dc']}, γ={result.best['gamma']}")
    t = Table(title=f"Test {', '.join(map(str, result.test_seasons))} – 1X2")
    for c in ("model", "zápasů", "brier", "log_loss"):
        t.add_column(c, justify="left" if c == "model" else "right")
    for r in result.metrics_1x2.itertuples(index=False):
        t.add_row(r[0], str(r[1]), f"{r[2]:.4f}", f"{r[3]:.4f}")
    console.print(t)
    for label, roi in result.roi.items():
        if roi.empty or roi["bets"].iloc[0] == 0:
            console.print(f"{label}: žádné tipy")
            continue
        lo, hi = result.roi_ci[label]
        console.print(f"ROI ({'uzavírací' if label == 'closing' else 'otevírací'} kurzy): "
                      f"{roi['roi'].iloc[0]:+.2%} z {int(roi['bets'].iloc[0])} sázek "
                      f"(95% CI {lo:+.1%} až {hi:+.1%}), úspěšnost {roi['hit_rate'].iloc[0]:.1%}, "
                      f"průměrný kurz {roi['avg_odds'].iloc[0]:.2f}")
    paths = write_report(result, config.path("reports_dir", "reports"))
    console.print(f"\nReport: {paths['html']}\nKalibrace: {paths['png']}\nSázky: {paths['csv']}")
    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
