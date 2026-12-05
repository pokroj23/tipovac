"""HTML report backtestu (s kalibračním grafem v SVG) + PNG + CSV sázek."""
from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .optimize import BacktestResult

TEMPLATES = Path(__file__).resolve().parent.parent / "output" / "templates"
MIN_BIN = 30  # koše s méně případy se v grafu nekreslí (jsou jen v tabulce)


def calibration_svg(cal: pd.DataFrame, title: str, width: int = 340, height: int = 300) -> str:
    """Kalibrační křivka: osa x = predikovaná p, osa y = skutečná četnost. Diagonála = dokonalá kalibrace."""
    cal = cal[cal["n"] >= MIN_BIN] if not cal.empty else cal
    pad_l, pad_r, pad_t, pad_b = 44, 12, 28, 38
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    def sx(v):
        return pad_l + v * pw

    def sy(v):
        return pad_t + (1 - v) * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}" class="cal">',
             f'<text x="{pad_l}" y="16" class="ct">{html.escape(title)}</text>']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{sx(0)}" x2="{sx(1)}" y1="{sy(t)}" y2="{sy(t)}" class="grid"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{sy(t) + 4}" class="tick" text-anchor="end">{t:.2f}</text>')
        parts.append(f'<text x="{sx(t)}" y="{pad_t + ph + 16}" class="tick" text-anchor="middle">{t:.2f}</text>')
    parts.append(f'<text x="{pad_l + pw / 2}" y="{height - 4}" class="axl" text-anchor="middle">'
                 f'predikovaná pravděpodobnost</text>')
    parts.append(f'<text transform="translate(11 {pad_t + ph / 2}) rotate(-90)" class="axl" '
                 f'text-anchor="middle">skutečná četnost</text>')
    parts.append(f'<line x1="{sx(0)}" y1="{sy(0)}" x2="{sx(1)}" y2="{sy(1)}" class="ref"/>')
    if not cal.empty:
        pts = " ".join(f"{sx(r.predicted):.1f},{sy(r.observed):.1f}" for r in cal.itertuples())
        parts.append(f'<polyline points="{pts}" class="line"/>')
        for r in cal.itertuples():
            tip = f"Predikce {r.predicted:.1%} · skutečnost {r.observed:.1%} · {r.n} případů"
            parts.append(f'<g class="pt"><circle cx="{sx(r.predicted):.1f}" cy="{sy(r.observed):.1f}" r="12" '
                         f'class="hit"><title>{tip}</title></circle>'
                         f'<circle cx="{sx(r.predicted):.1f}" cy="{sy(r.observed):.1f}" r="4.5" class="dot"/></g>')
    parts.append("</svg>")
    return "".join(parts)


def save_calibration_png(result: BacktestResult, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, cal, title in ((axes[0], result.calibration_1x2, "1X2 (všechny výsledky)"),
                           (axes[1], result.calibration_ou25, "Over 2,5 gólu")):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#9c9c9c", label="dokonalá kalibrace")
        cal = cal[cal["n"] >= MIN_BIN]
        ax.plot(cal["predicted"], cal["observed"], color="#257de0", lw=2, marker="o", ms=6, label="model")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("predikovaná pravděpodobnost")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("skutečná četnost")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _table(df: pd.DataFrame, pct: tuple[str, ...] = (), dec: dict[str, int] | None = None) -> str:
    if df is None or df.empty:
        return "<p class='muted'>Žádná data.</p>"
    dec = dec or {}
    out = df.copy()
    for c in out.columns:
        if c in pct:
            out[c] = out[c].map(lambda v: f"{v:+.1%}" if c in ("roi",) else f"{v:.1%}")
        elif c in dec:
            out[c] = out[c].map(lambda v, d=dec[c]: f"{v:.{d}f}")
    return out.to_html(index=False, classes="tbl", border=0, escape=True)


def write_report(result: BacktestResult, reports_dir: Path) -> dict[str, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    png = reports_dir / f"backtest_{stamp}_kalibrace.png"
    save_calibration_png(result, png)
    bets_csv = reports_dir / f"backtest_{stamp}_sazky.csv"
    all_bets = pd.concat([b.assign(kurzy=k) for k, b in result.bets.items() if not b.empty]) \
        if any(not b.empty for b in result.bets.values()) else pd.DataFrame()
    all_bets.to_csv(bets_csv, index=False, encoding="utf-8-sig")

    m1 = result.metrics_1x2
    model_ll = m1.loc[m1["model"] == "Model (ensemble)", "log_loss"]
    mkt_ll = m1.loc[m1["model"] == "Trh – uzavírací kurzy", "log_loss"]
    verdict = ""
    if len(model_ll) and len(mkt_ll):
        gap = float(model_ll.iloc[0] - mkt_ll.iloc[0])
        verdict = ("Model je přesnější než uzavírací kurzy trhu." if gap < 0 else
                   f"Model je o {gap:.4f} log-loss horší než uzavírací kurzy – trh je efektivnější. "
                   f"Kladná value pak často znamená chybu modelu, ne příležitost.")

    roi_rows = []
    for label, name in (("closing", "Uzavírací kurzy"), ("opening", "Otevírací kurzy")):
        r = result.roi.get(label)
        if r is not None and not r.empty and r["bets"].iloc[0] > 0:
            lo, hi = result.roi_ci.get(label, (float("nan"), float("nan")))
            roi_rows.append({"kurzy": name, "sázek": int(r["bets"].iloc[0]), "úspěšnost": r["hit_rate"].iloc[0],
                             "průměrný kurz": r["avg_odds"].iloc[0], "zisk (jednotky)": r["profit"].iloc[0],
                             "roi": r["roi"].iloc[0], "95% CI ROI": f"{lo:+.1%} až {hi:+.1%}",
                             "max. propad": r["max_drawdown"].iloc[0]})
    roi_df = pd.DataFrame(roi_rows)

    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    tpl = env.get_template("backtest.html")
    page = tpl.render(
        r=result, generated=datetime.now().strftime("%d. %m. %Y %H:%M"), verdict=verdict,
        best=result.best,
        cal_1x2=calibration_svg(result.calibration_1x2, "1X2 – všechny výsledky"),
        cal_ou=calibration_svg(result.calibration_ou25, "Over 2,5 gólu"),
        t_m1=_table(result.metrics_1x2, dec={"brier": 4, "log_loss": 4}),
        t_mou=_table(result.metrics_ou25, dec={"brier": 4, "log_loss": 4}),
        t_cal1=_table(result.calibration_1x2, pct=("predicted", "observed")),
        t_calou=_table(result.calibration_ou25, pct=("predicted", "observed")),
        t_roi=_table(roi_df, pct=("úspěšnost", "roi"), dec={"průměrný kurz": 2, "zisk (jednotky)": 1,
                                                            "max. propad": 1}),
        t_roi_thr=_table(result.roi_by_threshold, pct=("úspěšnost", "roi"), dec={"průměrný kurz": 2}),
        t_roi_m=_table(result.roi_by_market.get("closing"), pct=("hit_rate", "roi"),
                       dec={"bets": 0, "avg_odds": 2, "profit": 1, "max_drawdown": 1}),
        t_roi_c=_table(result.roi_by_competition.get("closing"), pct=("hit_rate", "roi"),
                       dec={"bets": 0, "avg_odds": 2, "profit": 1, "max_drawdown": 1}),
        t_grid=_table(result.grid.head(10), dec={"logloss_1x2": 4, "brier_1x2": 4}),
        png_name=png.name, csv_name=bets_csv.name,
    )
    html_path = reports_dir / f"backtest_{stamp}.html"
    html_path.write_text(page, encoding="utf-8")
    (reports_dir / "backtest_latest.html").write_text(page, encoding="utf-8")
    return {"html": html_path, "png": png, "csv": bets_csv}
