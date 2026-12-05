"""Výpis predikcí a tipů do terminálu (rich)."""
from __future__ import annotations

from rich.console import Console
from rich.table import Table

from ..app import PredictionRun, local_time


def pct(p: float) -> str:
    return f"{p * 100:.0f} %"


def print_run(run: PredictionRun, console: Console, tz: str, competition_names: dict[str, str]) -> None:
    if not run.matches:
        console.print("[yellow]Žádné zápasy k predikci.[/yellow]")
    by_comp: dict[str, list] = {}
    for m in run.matches:
        by_comp.setdefault(m.competition, []).append(m)
    for code, matches in by_comp.items():
        t = Table(title=f"{competition_names.get(code, code)} – pravděpodobnosti", title_justify="left",
                  header_style="bold")
        for col, just in (("Datum", "left"), ("Zápas", "left"), ("1", "right"), ("X", "right"), ("2", "right"),
                          ("O2.5", "right"), ("BTTS", "right"), ("xG", "right"), ("Skóre", "left")):
            t.add_column(col, justify=just, no_wrap=col not in ("Zápas",))
        for m in sorted(matches, key=lambda x: x.utc_date):
            p, mk = m.prediction.p_final, m.prediction.markets
            score, score_p = m.prediction.top_scores[0]
            t.add_row(local_time(m.utc_date, tz), f"{m.home} – {m.away}", pct(p[0]), pct(p[1]), pct(p[2]),
                      pct(mk[("OU2.5", "Over")]), pct(mk[("BTTS", "Yes")]),
                      f"{m.prediction.xg_home:.1f}:{m.prediction.xg_away:.1f}", f"{score} ({score_p * 100:.0f} %)")
        console.print(t)

    tips = run.tips
    if tips:
        t = Table(title="Doporučené tipy (seřazeno podle value)", title_justify="left", header_style="bold",
                  show_lines=True)
        for col, just in (("Zápas", "left"), ("Tip", "left"), ("Kurz", "right"), ("P modelu", "right"),
                          ("Fér. kurz", "right"), ("P trhu", "right"), ("Value", "right"), ("Zdůvodnění", "left")):
            t.add_column(col, justify=just, overflow="fold")
        for tip in tips:
            t.add_row(f"{tip.home} – {tip.away}\n[dim]{tip.competition} · {local_time(tip.utc_date, tz)}[/dim]",
                      tip.label, f"{tip.odds:.2f}", pct(tip.p_model), f"{tip.fair_odds:.2f}",
                      "–" if tip.p_market is None else pct(tip.p_market),
                      f"[green]{tip.value * 100:+.1f} %[/green]", tip.reasoning)
        console.print(t)
    elif run.matches:
        console.print("[dim]Žádný tip nesplňuje podmínky (kurz ≥ min_odds a value > min_value).[/dim]")
    for w in run.warnings:
        console.print(f"[yellow]! {w}[/yellow]")
