"""Webová aplikace Tipovače (Streamlit).

    .\\.venv\\Scripts\\streamlit run web.py      (nebo dvojklik na web.bat)
"""
from __future__ import annotations

import hmac
import os
from datetime import datetime

import pandas as pd
import streamlit as st

from tipovac.app import PredictionRun, local_time, run_predictions
from tipovac.config import load_config
from tipovac.db import Database
from tipovac.output.export import predictions_frame, tips_frame

st.set_page_config(page_title="Tipovač", page_icon="⚽", layout="wide")


def load_secrets() -> dict:
    """Na Streamlit Cloudu jsou API klíče a heslo v nastavení aplikace (Secrets), lokálně v .env."""
    try:
        return {k: str(v) for k, v in st.secrets.items() if not isinstance(v, dict)}
    except Exception:                    # lokálně bez .streamlit/secrets.toml
        return {}


SECRETS = load_secrets()
for _k, _v in SECRETS.items():
    os.environ.setdefault(_k, _v)       # load_config čte klíče z prostředí


def password_ok() -> bool:
    expected = SECRETS.get("APP_PASSWORD") or os.environ.get("APP_PASSWORD", "")
    if not expected:                     # lokální běh bez hesla
        return True
    if st.session_state.get("auth"):
        return True
    st.title("⚽ Tipovač")
    pwd = st.text_input("Heslo", type="password")
    if pwd:
        if hmac.compare_digest(pwd.encode(), expected.encode()):
            st.session_state["auth"] = True
            st.rerun()
        st.error("Špatné heslo.")
    return False


if not password_ok():
    st.stop()


@st.cache_resource
def base_config():
    return load_config()


def compute(codes: list[str], days: int, min_odds: float, min_value: float, update: bool) -> PredictionRun:
    cfg = base_config().with_overrides({"tips.min_odds": min_odds, "tips.min_value": min_value})
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.db_path)          # nové spojení v každém běhu (Streamlit pracuje ve vláknech)
    try:
        return run_predictions(cfg, db, codes, days, update=update)
    finally:
        db.close()


def pct(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{x * 100:.0f} %"


config = base_config()
tz = str(config.get("timezone", "Europe/Prague"))
names = {c.code: c.name for c in config.competitions.values()}
tips_cfg = config.section("tips")

# --- nastavení a tlačítko (nahoře na stránce, aby bylo vidět i na mobilu) --------------
st.markdown("### ⚽ Tipovač")
has_run = "run" in st.session_state
with st.expander("⚙️ Nastavení (soutěže, dny, kurz, value)", expanded=not has_run):
    codes = st.multiselect("Soutěže", list(names), default=["PL", "LL", "SA", "BL", "L1"],
                           format_func=lambda c: f"{names[c]} ({c})")
    days = st.slider("Počet dní dopředu", 1, 14, 3)
    col_o, col_v = st.columns(2)
    min_odds = col_o.number_input("Minimální kurz", 1.01, 20.0, float(tips_cfg.get("min_odds", 1.5)), 0.05)
    min_value = col_v.number_input("Minimální value", -0.5, 2.0, float(tips_cfg.get("min_value", 0.0)), 0.01,
                                   help="value = p_modelu × kurz − 1")
    update = st.checkbox("Stáhnout čerstvá data", True,
                         help="Vypnuto = jen z lokální cache (rychlejší, bez volání API)")
    st.caption("Model v backtestu nebyl přesnější než sázkové kanceláře (ROI tipů ≈ −10 %). "
               "Tipy ber jako podklad k úvaze, ne jako jistotu.")

go = st.button("🔄 Přepočítat predikce" if has_run else "▶️ Spočítat predikce", type="primary",
               width="stretch", disabled=not codes)
if not codes:
    st.caption("Vyber v nastavení aspoň jednu soutěž.")

if go:
    with st.spinner("Stahuji data a počítám predikce… (první běh může trvat i minutu)"):
        st.session_state["run"] = compute(codes, days, min_odds, min_value, update)
    st.rerun()                           # znovu vykreslit se sbaleným nastavením

run: PredictionRun | None = st.session_state.get("run")

tab_tips, tab_matches, tab_bt = st.tabs(["💰 Tipy", "📊 Zápasy", "🧪 Backtest"])

if run is None:
    with tab_tips:
        st.info("Vyber soutěže v nastavení a klikni na **Spočítat predikce**.")
else:
    for w in run.warnings:
        st.warning(w)
    st.caption(f"Spočítáno {run.generated.astimezone().strftime('%d. %m. %Y %H:%M')} · "
               f"{', '.join(names.get(c, c) for c in run.competitions)} · {run.days} dní · "
               f"{len(run.matches)} zápasů · {len(run.tips)} tipů")

    # --- tipy ----------------------------------------------------------------------------
    with tab_tips:
        if not run.tips:
            st.info("Žádný zápas nesplňuje podmínky (kurz, value). Zkus snížit minimální kurz nebo value.")
        elif not st.toggle("Zobrazit jako tabulku", False, help="Tabulka se hodí spíš na počítač"):
            for t in run.tips:
                with st.container(border=True):
                    st.markdown(f"**{t.label}** @ **{t.odds:.2f}** · value **{t.value * 100:+.1f} %**  \n"
                                f"{t.home} – {t.away}")
                    st.caption(f"{local_time(t.utc_date, tz)} · {names.get(t.competition, t.competition)} · "
                               f"model {pct(t.p_model)} · trh {pct(t.p_market)} · "
                               f"férový kurz {t.fair_odds:.2f}")
                    if t.reasoning:
                        st.caption(t.reasoning)
        else:
            tf = pd.DataFrame([{
                "Datum": local_time(t.utc_date, tz), "Soutěž": t.competition, "Zápas": f"{t.home} – {t.away}",
                "Tip": t.label, "Kurz": t.odds, "P modelu": t.p_model * 100, "Férový kurz": t.fair_odds,
                "P trhu": None if t.p_market is None else t.p_market * 100, "Value": t.value * 100,
                "Zdůvodnění": t.reasoning} for t in run.tips])
            st.dataframe(tf, hide_index=True, width="stretch", height=min(700, 38 + 35 * len(tf)),
                         column_config={
                             "Kurz": st.column_config.NumberColumn(format="%.2f"),
                             "P modelu": st.column_config.NumberColumn(format="%.0f %%"),
                             "Férový kurz": st.column_config.NumberColumn(format="%.2f"),
                             "P trhu": st.column_config.NumberColumn(format="%.0f %%"),
                             "Value": st.column_config.NumberColumn(format="%+.1f %%"),
                             "Zdůvodnění": st.column_config.TextColumn(width="large")})
        if run.tips:
            stamp = run.generated.strftime("%Y%m%d_%H%M")
            st.download_button("Stáhnout tipy (CSV)", tips_frame(run, tz).to_csv(index=False).encode("utf-8-sig"),
                               f"tipy_{stamp}.csv", "text/csv")

    # --- zápasy --------------------------------------------------------------------------
    with tab_matches:
        if not run.matches:
            st.info("V zadaném období nejsou žádné zápasy.")
        for comp in run.competitions:
            ms = sorted((m for m in run.matches if m.competition == comp), key=lambda m: m.utc_date)
            if not ms:
                continue
            st.subheader(names.get(comp, comp))
            for m in ms:
                p, mk, pr = m.prediction.p_final, m.prediction.markets, m.prediction
                title = (f"{local_time(m.utc_date, tz)} · **{m.home} – {m.away}** · "
                         f"1 {pct(p[0])} · X {pct(p[1])} · 2 {pct(p[2])}"
                         + (f" · 💰 {len(m.tips)} tip" if m.tips else ""))
                with st.expander(title):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Očekávané góly", f"{pr.xg_home:.1f} : {pr.xg_away:.1f}")
                    c2.metric("Over 2,5", pct(mk[("OU2.5", "Over")]))
                    c3.metric("Oba dají gól", pct(mk[("BTTS", "Yes")]))
                    c4.metric("Elo", f"{pr.comp.elo_home:.0f} : {pr.comp.elo_away:.0f}")
                    st.markdown(
                        f"**Dvojitá šance:** 1X {pct(mk[('DC', '1X')])} · 12 {pct(mk[('DC', '12')])} · "
                        f"X2 {pct(mk[('DC', 'X2')])}  \n"
                        f"**Over:** 1,5 {pct(mk[('OU1.5', 'Over')])} · 2,5 {pct(mk[('OU2.5', 'Over')])} · "
                        f"3,5 {pct(mk[('OU3.5', 'Over')])}  \n"
                        f"**Nejpravděpodobnější skóre:** "
                        + " · ".join(f"{s} ({pct(q)})" for s, q in pr.top_scores[:3]))
                    if not m.has_odds:
                        st.caption("Bez kurzů – tipy nelze spočítat.")
                    for t in m.tips:
                        st.success(f"**{t.label}** @ {t.odds:.2f} · model {pct(t.p_model)} · "
                                   f"value {t.value * 100:+.1f} %  \n{t.reasoning}")
        if run.matches:
            st.download_button("Stáhnout pravděpodobnosti (CSV)",
                               predictions_frame(run, tz).to_csv(index=False).encode("utf-8-sig"),
                               f"predikce_{run.generated.strftime('%Y%m%d_%H%M')}.csv", "text/csv")

# --- backtest ------------------------------------------------------------------------
with tab_bt:
    report = config.path("reports_dir", "reports") / "backtest_latest.html"
    if report.exists():
        st.caption(f"Report z {datetime.fromtimestamp(report.stat().st_mtime).strftime('%d. %m. %Y %H:%M')}. "
                   "Nový vytvoříš příkazem `python backtest.py`.")
        st.iframe(report.read_text(encoding="utf-8"), height=1800)
    else:
        st.info("Backtest ještě neproběhl. Spusť `python backtest.py`.")
