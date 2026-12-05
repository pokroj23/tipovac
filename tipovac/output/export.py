"""Export predikcí do CSV a HTML."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..app import PredictionRun, local_time

TEMPLATES = Path(__file__).resolve().parent / "templates"


def predictions_frame(run: PredictionRun, tz: str) -> pd.DataFrame:
    rows = []
    for m in run.matches:
        p, mk = m.prediction.p_final, m.prediction.markets
        rows.append({
            "datum": local_time(m.utc_date, tz), "soutez": m.competition, "domaci": m.home, "hoste": m.away,
            "p_1": p[0], "p_X": p[1], "p_2": p[2],
            "p_1X": mk[("DC", "1X")], "p_12": mk[("DC", "12")], "p_X2": mk[("DC", "X2")],
            "p_over_1_5": mk[("OU1.5", "Over")], "p_over_2_5": mk[("OU2.5", "Over")],
            "p_over_3_5": mk[("OU3.5", "Over")], "p_btts": mk[("BTTS", "Yes")],
            "xg_domaci": m.prediction.xg_home, "xg_hoste": m.prediction.xg_away,
            "skore_1": m.prediction.top_scores[0][0], "skore_2": m.prediction.top_scores[1][0],
            "skore_3": m.prediction.top_scores[2][0],
            "elo_domaci": m.prediction.comp.elo_home, "elo_hoste": m.prediction.comp.elo_away,
            "dixon_coles": m.prediction.comp.dc_used, "kurzy": m.has_odds,
        })
    return pd.DataFrame(rows)


def tips_frame(run: PredictionRun, tz: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "datum": local_time(t.utc_date, tz), "soutez": t.competition, "domaci": t.home, "hoste": t.away,
        "trh": t.market, "vyber": t.selection, "tip": t.label, "kurz": t.odds, "sazkovka": t.bookmaker,
        "p_model": round(t.p_model, 4), "ferovy_kurz": round(t.fair_odds, 2),
        "p_trh": None if t.p_market is None else round(t.p_market, 4), "value": round(t.value, 4),
        "zduvodneni": t.reasoning} for t in run.tips])


def write_csv(run: PredictionRun, out_dir: Path, tz: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = run.generated.strftime("%Y%m%d_%H%M")
    p1, p2 = out_dir / f"predikce_{stamp}.csv", out_dir / f"tipy_{stamp}.csv"
    predictions_frame(run, tz).to_csv(p1, index=False, encoding="utf-8-sig", float_format="%.4f")
    tips_frame(run, tz).to_csv(p2, index=False, encoding="utf-8-sig")
    return p1, p2


def write_html(run: PredictionRun, out_dir: Path, tz: str, competition_names: dict[str, str],
               settings: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    env.filters["pct"] = lambda p: "–" if p is None else f"{p * 100:.0f} %"
    env.filters["lt"] = lambda ts: local_time(ts, tz)
    page = env.get_template("predictions.html").render(
        run=run, names=competition_names, settings=settings,
        generated=run.generated.astimezone().strftime("%d. %m. %Y %H:%M"),
        matches=sorted(run.matches, key=lambda m: m.utc_date))
    path = out_dir / f"predikce_{run.generated.strftime('%Y%m%d_%H%M')}.html"
    path.write_text(page, encoding="utf-8")
    (out_dir / "predikce_latest.html").write_text(page, encoding="utf-8")
    return path
