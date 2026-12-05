# Tipovač – predikce fotbalových zápasů a value tipy

Aplikace v Pythonu, která pro evropské ligy a poháry spočítá pravděpodobnosti výsledků
(Dixon-Coles + Elo), odvodí z nich sázkové trhy a navrhne **value tipy s kurzem ≥ 1,5**.

Podporované soutěže (rozšiřitelné v `config.yaml`): Premier League (`PL`), La Liga (`LL`),
Serie A (`SA`), Bundesliga (`BL`), Ligue 1 (`L1`), Chance Liga (`CZ`), Liga mistrů (`CL`),
Evropská liga (`EL`), Konferenční liga (`ECL`).

> **Nejdřív si přečti výsledek backtestu níže.** Model je dobře kalibrovaný, ale na top ligách
> je méně přesný než uzavírací kurzy sázkových kanceláří, a jeho tipy s kladnou value
> v backtestu prodělávaly. Kladná „value“ je zatím informace o neshodě modelu s trhem, ne záruka zisku.

---

## Instalace

```powershell
cd C:\TatkaCC
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env        # a doplň API klíče (volitelné, viz níže)
```

Python 3.11+ (testováno na 3.12). Na Windows je potřeba balíček `tzdata` (je v requirements).

## Zdroje dat

| Zdroj | Klíč | Free limit | Co poskytuje |
|---|---|---|---|
| [football-data.co.uk](https://www.football-data.co.uk) | ne | bez limitu | výsledky + historické kurzy (1X2, O/U 2,5, otevírací i uzavírací) a rozpis s kurzy na nejbližší dny pro 5 top lig |
| [football-data.org](https://www.football-data.org) | `FOOTBALL_DATA_ORG_KEY` | 10 req/min | výsledky a rozpis: PL, La Liga, Serie A, Bundesliga, Ligue 1, **Liga mistrů** |
| [API-Football](https://www.api-football.com) | `API_FOOTBALL_KEY` | 100 req/den, **jen starší sezóny (~2022–2024)** | free: historie Chance Ligy, EL, KL. **Pro** (~19 USD/měs.): aktuální sezóna všech soutěží, zranění, statistiky hráčů, kurzy všech trhů (vč. BTTS, dvojité šance, O/U 1,5/3,5) |
| [The Odds API](https://the-odds-api.com) | `ODDS_API_KEY` | 500 kreditů/měsíc | aktuální kurzy 1X2 + O/U (5 lig + LM, EL, KL, **ne česká liga**) |

**Co funguje bez klíčů:** predikce a tipy pro 5 top lig (rozpis a kurzy z football-data.co.uk)
a kompletní backtest.
**S free klíči:** přibude Liga mistrů (football-data.org) a kurzy pro poháry (The Odds API).
**S API-Football Pro:** Chance Liga, EL, KL, absence hráčů a trhy BTTS a dvojitá šance.
Stačí v `.env` nastavit `API_FOOTBALL_PLAN=pro`.

Klíče se čtou výhradně z `.env`, který je v `.gitignore`. Do SQLite cache ani do logu se nedostanou.
Všechny odpovědi API se cachují v `data/tipovac.sqlite` (dohrané sezóny natrvalo, rozpis 12 h,
kurzy 1 h). Aplikace hlídá denní a měsíční kvóty a při jejich docházení varuje.

## Webová aplikace

Dvojklik na **`web.bat`** (nebo `.\.venv\Scripts\streamlit run web.py`) otevře v prohlížeči
`http://localhost:8501`. Vlevo vybereš soutěže, počet dní, minimální kurz a value, pak klikneš
na **Spočítat predikce**. Záložky: **Tipy** (tabulka + CSV), **Zápasy** (pravděpodobnosti všech trhů
a nejpravděpodobnější skóre) a **Backtest** (poslední report). Aplikace běží, dokud je otevřené
černé okno. Zavřením okna ji vypneš.

### Online (Streamlit Community Cloud, zdarma)

1. Nahraj kód do **soukromého** repozitáře na GitHubu (`.env` a databáze se nenahrávají).
2. Na [share.streamlit.io](https://share.streamlit.io) se přihlas přes GitHub a zvol **Create app**,
   pak repozitář, větev `main`, soubor `web.py` a v *Advanced settings* Python 3.12.
3. Do **Secrets** vlož obsah `.streamlit/secrets.toml.example` se skutečným heslem
   (`APP_PASSWORD`) a případnými API klíči.
4. Po spuštění dostaneš odkaz `https://<název>.streamlit.app`. Bez hesla aplikaci nikdo neotevře.

Databáze se na serveru vytvoří prázdná a data se stáhnou při prvním výpočtu (asi 15 s).
Po delší nečinnosti aplikace usne, při dalším otevření se probudí a data stáhne znovu.

## Použití z příkazové řádky

```powershell
# predikce a tipy na 3 dny (výchozí: všechny soutěže)
.\.venv\Scripts\python predict.py --league CL --days 3
.\.venv\Scripts\python predict.py --league PL,BL --days 7 --csv --html
.\.venv\Scripts\python predict.py --min-odds 1.8 --min-value 0.05
.\.venv\Scripts\python predict.py --no-update          # jen z lokální cache

# stažení dat (např. před backtestem)
.\.venv\Scripts\python update_data.py --league PL,LL,SA,BL,L1 --seasons 2021-2026

# walk-forward backtest + report do reports/
.\.venv\Scripts\python backtest.py
.\.venv\Scripts\python backtest.py --fast --league PL   # bez ladění, jen jedna liga

# testy
.\.venv\Scripts\python -m pytest
```

Ukázka výstupu (`predict.py --league BL`):

```
Bundesliga – pravděpodobnosti
│ Datum           │ Zápas                     │    1 │    X │    2 │ O2.5 │ BTTS │      xG │ Skóre      │
│ pá 04.12. 20:30 │ Bayern Munich – Paderborn │ 80 % │ 13 % │  7 % │ 78 % │ 59 % │ 3.1:1.0 │ 3:0 (9 %)  │
│ so 05.12. 15:30 │ RB Leipzig – Mainz        │ 63 % │ 21 % │ 17 % │ 69 % │ 64 % │ 2.3:1.2 │ 2:1 (10 %) │

Doporučené tipy (seřazeno podle value)
│ Zápas                 │ Tip               │ Kurz │ P modelu │ Fér. kurz │ P trhu │   Value │ Zdůvodnění
│ Schalke 04 – Dortmund │ Méně než 2,5 gólu │ 2.37 │     63 % │      1.59 │   39 % │ +48.9 % │ Forma 5 z.: 0,4 vs 1,9 b/z
│ BL · ne 06.12. 15:30  │                   │      │          │           │        │         │ (LDLLD / LWWDW); góly doma 0,0:0,6, ...
```

`--csv` uloží `output/predikce_*.csv` (všechny trhy, top 3 skóre, Elo) a `output/tipy_*.csv`.
`--html` uloží `output/predikce_*.html` a `output/predikce_latest.html`.

## Jak to funguje

**Síla týmu** (`tipovac/features/`):
pořadí a body na zápas, forma za posledních 5 a 10 zápasů s exponenciálním útlumem
(`form.decay`), góly doma a venku, útok a obrana relativně k průměru ligy, průběžné Elo
(domácí výhoda, násobitel podle rozdílu skóre, regrese k průměru na začátku sezóny, start podle země),
absence (impact hráče = podíl na gólech a asistencích + podíl na minutách, váhy v `absences.*`)
a síla ligy z UEFA koeficientu pro poháry.

**Model** (`tipovac/model/`):
1. **Dixon-Coles** pro každou ligu: max. věrohodnost s analytickým gradientem, časový útlum ξ, korekce ρ
   pro nízká skóre a matice skóre 0:0–6:6. U pohárů se útok a obrana posunou o `γ · ln(koef. ligy)`.
2. **Elo → 1X2** ordinální logistickou regresí, fitovanou na historii.
3. **Ensemble:** `P = w·P_DC + (1−w)·P_Elo`. Váha `w` a útlum ξ se ladí v backtestu.
   Matice skóre se přeškáluje na výsledné 1X2, takže všechny trhy jsou navzájem konzistentní.
4. **Trhy:** 1X2, dvojitá šance, O/U 1,5/2,5/3,5, BTTS a 3 nejpravděpodobnější skóre.

**Tipy** (`tipovac/betting/`): marže sázkové kanceláře se odstraní Shinovou metodou
(nebo proporcionálně), aby šlo zobrazit férovou pravděpodobnost trhu.
`value = p_modelu × kurz − 1`. Zobrazí se jen tipy s `min_odds ≤ kurz ≤ max_odds` a `value > min_value`,
seřazené podle value, každý s krátkým zdůvodněním (forma, góly, Elo rozdíl, pořadí, absence).

## Konfigurace (`config.yaml`)

| Klíč | Význam |
|---|---|
| `competitions.*` | soutěže a jejich ID u zdrojů. Novou přidáš blokem s `type`, `country` a `ids` |
| `sources.*` | pořadí zdrojů pro výsledky, rozpis, kurzy a absence |
| `tips.min_odds` / `tips.min_value` / `tips.max_odds` | hranice tipů (výchozí 1,5 / 0 / 10) |
| `tips.odds_choice` | `avg` (průměr sázkovek), `max`, nebo konkrétní sázkovka (`b365`, `pinnacle`) |
| `tips.margin_method` | `shin` nebo `proportional` |
| `model.*` | ξ, ridge, okno historie, váha ensemble |
| `elo.*`, `form.*`, `absences.*`, `league_strength.*` | parametry charakteristik týmu |
| `backtest.*` | soutěže, sezóny (warm-up / ladění / test), grid parametrů |

Když `update_data.py` nebo `predict.py` založí nový tým, protože ho nenapároval na existující
(jiný zápis názvu u jiného zdroje), doplň řádek do `tipovac/team_aliases.yaml`.

**Přidání soutěže**, např. Eredivisie:

```yaml
  NL:
    name: Eredivisie
    type: league
    country: NED
    ids: {football_data_org: DED, api_football: 88, odds_api: soccer_netherlands_eredivisie, football_data_couk: N1}
```

Pak doplň `NED` do `elo.initial_by_country` a `league_strength.uefa_coefficients`.

## Backtest – výsledek (5 top lig, prosinec 2026)

Walk-forward: model se přetrénovává každý týden jen na zápasech odehraných před daným týdnem.
Test na to, že predikce nezávisí na budoucích datech, je v `tests/test_backtest_output.py`.
Parametry se ladily na sezóně 2023/24, test proběhl na 2024/25 a 2025/26 (3 504 zápasů).
Úplný report je v `reports/backtest_latest.html`.

| 1X2 (test) | Brier | Log-loss |
|---|---|---|
| Model (ensemble, váha DC 0,6) | 0,5903 | 0,9900 |
| Jen Dixon-Coles | 0,5922 | 0,9951 |
| Jen Elo | 0,5923 | 0,9929 |
| Trh – otevírací kurzy | 0,5775 | 0,9705 |
| Trh – uzavírací kurzy | 0,5760 | 0,9684 |
| Naivní model | 0,6505 | 1,0746 |

- **Kalibrace 1X2 je velmi dobrá.** Pravděpodobnosti modelu odpovídají skutečným četnostem.
- **O/U 2,5:** model je v krajních hodnotách příliš sebejistý. Když dává Over 15–30 %, skutečnost je 37–39 %.
- **ROI tipů (kurz ≥ 1,5, value > 0):** −10,6 % z 5 663 sázek (95% CI −14 % až −7 %).
  S vyšším prahem value se ROI zhoršuje: value > 0,2 dává −18 %.
  Model se s trhem nejvíc rozchází právě tam, kde se mýlí sám.

**Závěr:** model jako odhad pravděpodobností funguje, ale na top 5 ligách výhodu proti trhu nemá.
Tipy ber jako podklad k úvaze, ne jako doporučení k sázce.
Co by mohlo pomoct (zatím neimplementováno): xG data místo gólů, absence a sestavy (API-Football Pro),
kalibrace O/U modelu, slabší trhy (Chance Liga, KL), kde bývají kurzy méně přesné,
a kombinace modelu s férovou pravděpodobností trhu.

## Struktura projektu

```
predict.py, update_data.py, backtest.py      CLI
config.yaml, .env.example, requirements.txt
tipovac/
  config.py, db.py, http.py, teams.py, team_aliases.yaml, data_service.py, app.py
  providers/    football_data_couk, football_data_org, api_football, odds_api, registry
  features/     standings, form, strength, elo, absences, league_strength
  model/        dixon_coles, elo_model, ensemble, markets, predictor
  betting/      margin, selection, reasoning
  backtest/     walkforward, metrics, optimize, report
  output/       console, export, templates/
tests/          pytest (71 testů, HTTP je mockované)
```

`tipovac.app.run_predictions()` vrací strukturovaný výsledek, takže na něj jde později
napojit jednoduchý web (Streamlit) bez změn v jádru.
