"""Výběr value tipů: pravděpodobnost modelu vs. kurz sázkové kanceláře."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..records import MARKETS
from .margin import fair_probs


@dataclass
class Tip:
    match_key: str
    competition: str
    utc_date: pd.Timestamp
    home: str
    away: str
    market: str
    selection: str
    label: str
    p_model: float
    odds: float
    bookmaker: str
    p_market: float | None     # férová pravděpodobnost trhu po odstranění marže
    value: float               # p_model * odds − 1
    reasoning: str = ""

    @property
    def fair_odds(self) -> float:
        return 1.0 / self.p_model if self.p_model > 0 else float("inf")

    @property
    def edge(self) -> float | None:
        return None if self.p_market is None else self.p_model - self.p_market


def label_for(market: str, selection: str, home: str, away: str) -> str:
    if market == "1X2":
        return {"1": f"Výhra {home}", "X": "Remíza", "2": f"Výhra {away}"}[selection]
    if market == "DC":
        return {"1X": f"{home} neprohraje (1X)", "12": "Nebude remíza (12)", "X2": f"{away} neprohraje (X2)"}[selection]
    if market.startswith("OU"):
        line = market[2:].replace(".", ",")
        return f"{'Více' if selection == 'Over' else 'Méně'} než {line} gólu"
    if market == "BTTS":
        return "Oba týmy dají gól" if selection == "Yes" else "Aspoň jeden tým nedá gól"
    return f"{market} {selection}"


def _odds_for_bookmaker(odds: pd.DataFrame, choice: str, closing: bool) -> pd.DataFrame:
    o = odds[odds["is_closing"].astype(bool) == closing] if "is_closing" in odds else odds
    return o[o["bookmaker"] == choice]


def best_available(odds: pd.DataFrame, choice: str, closing: bool = False) -> pd.DataFrame:
    """Kurzy podle volby (avg/max/sázkovka). Když volba chybí, použije 'avg', pak cokoli."""
    for bm in (choice, "avg", "max"):
        sub = _odds_for_bookmaker(odds, bm, closing)
        if not sub.empty:
            return sub
    o = odds[odds["is_closing"].astype(bool) == closing] if "is_closing" in odds else odds
    return o.drop_duplicates(["market", "selection"])


def market_fair(odds: pd.DataFrame, market: str, method: str) -> dict[str, float] | None:
    """Férové pravděpodobnosti trhu (všechny výběry trhu musí mít kurz)."""
    sels = MARKETS[market]
    sub = odds[odds["market"] == market].drop_duplicates("selection").set_index("selection")["price"]
    if market == "DC" or not all(s in sub.index for s in sels):
        return None  # DC se překrývá (součet ≠ 1) – férové p z 1X2
    p = fair_probs([sub[s] for s in sels], method)
    return dict(zip(sels, p))


def select_tips(match_key: str, competition: str, utc_date, home: str, away: str,
                model_probs: dict[tuple[str, str], float], odds: pd.DataFrame, cfg: dict,
                closing: bool = False) -> list[Tip]:
    """Vrátí tipy s kurzem ≥ min_odds a value > min_value, seřazené podle value."""
    if odds is None or odds.empty:
        return []
    min_odds = float(cfg.get("min_odds", 1.5))
    max_odds = float(cfg.get("max_odds", 100.0))
    min_value = float(cfg.get("min_value", 0.0))
    method = str(cfg.get("margin_method", "shin"))
    markets = list(cfg.get("markets", MARKETS.keys()))
    chosen = best_available(odds, str(cfg.get("odds_choice", "avg")), closing)
    fair_src = best_available(odds, "avg", closing)

    tips: list[Tip] = []
    fair_cache: dict[str, dict[str, float] | None] = {}
    for market in markets:
        if market not in MARKETS:
            continue
        fair_cache[market] = market_fair(fair_src, market, method)
        if market == "DC" and fair_cache.get("1X2") is None:
            fair_cache["1X2"] = market_fair(fair_src, "1X2", method)
        for sel in MARKETS[market]:
            row = chosen[(chosen["market"] == market) & (chosen["selection"] == sel)]
            if row.empty:
                continue
            price = float(row["price"].iloc[0])
            p = model_probs.get((market, sel))
            if p is None or not (min_odds <= price <= max_odds):
                continue
            value = p * price - 1.0
            if value <= min_value:
                continue
            fair = fair_cache.get(market)
            if market == "DC":
                f12 = fair_cache.get("1X2")
                p_mkt = None if f12 is None else sum(f12[c] for c in sel)  # "1X" → P(1) + P(X)
            else:
                p_mkt = None if fair is None else fair[sel]
            tips.append(Tip(match_key, competition, utc_date, home, away, market, sel,
                            label_for(market, sel, home, away), p, price, str(row["bookmaker"].iloc[0]),
                            p_mkt, value))
    tips.sort(key=lambda t: t.value, reverse=True)
    return tips
