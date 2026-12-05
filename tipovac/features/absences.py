"""Dopad absencí klíčových hráčů na útočnou a obrannou sílu.

Ofenzivní hráči (F, M): impact = w_g * podíl na (góly + 0,7·asistence) + w_m * podíl na minutách
Defenzivní hráči (D, G): impact = podíl na minutách × 11 / 5 (stabilní obránce/brankář ≈ 0,2)

attack_mult  = max(min_mult, 1 − attack_weight × Σ impact chybějících ofenzivních)
defence_mult = min(max_def,  1 + defence_weight × Σ impact chybějících defenzivních)
(defence_mult > 1 znamená, že tým bude inkasovat víc.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..records import InjuryRecord, PlayerStat


@dataclass
class PlayerImpact:
    player_id: str
    name: str
    position: str
    attack: float
    defence: float


@dataclass
class AbsenceEffect:
    attack_mult: float = 1.0
    defence_mult: float = 1.0
    key_missing: list[str] = field(default_factory=list)
    n_missing: int = 0
    known: bool = False   # máme vůbec data o absencích?


def player_impacts(stats: list[PlayerStat], cfg: dict) -> dict[str, PlayerImpact]:
    if not stats:
        return {}
    aw = float(cfg.get("assist_weight", 0.7))
    wg = float(cfg.get("goal_share_weight", 0.7))
    wm = float(cfg.get("minutes_share_weight", 0.3))
    total_contrib = sum(s.goals + aw * s.assists for s in stats) or 1.0
    total_minutes = sum(s.minutes for s in stats) or 1.0
    out = {}
    for s in stats:
        contrib_share = (s.goals + aw * s.assists) / total_contrib
        minutes_share = s.minutes / total_minutes
        attack = wg * contrib_share + wm * minutes_share if s.position in ("F", "M") else 0.5 * wg * contrib_share
        defence = minutes_share * 11 / 5 if s.position in ("D", "G") else 0.0
        out[s.player_id] = PlayerImpact(s.player_id, s.player_name, s.position, attack, defence)
    return out


def absence_effect(injuries: list[InjuryRecord] | None, stats: list[PlayerStat], cfg: dict) -> AbsenceEffect:
    if injuries is None or not cfg.get("enabled", True):
        return AbsenceEffect()
    impacts = player_impacts(stats, cfg)
    qf = float(cfg.get("questionable_factor", 0.5))
    key_thr = float(cfg.get("key_player_threshold", 0.15))
    att_loss = def_loss = 0.0
    key = []
    for inj in injuries:
        imp = impacts.get(inj.player_id)
        if imp is None:
            continue
        f = qf if inj.status.lower().startswith("question") else 1.0
        att_loss += f * imp.attack
        def_loss += f * imp.defence
        if max(imp.attack, imp.defence) >= key_thr:
            key.append(imp.name + (" (?)" if f < 1 else ""))
    attack_mult = max(float(cfg.get("min_multiplier", 0.7)), 1 - float(cfg.get("attack_weight", 0.6)) * att_loss)
    defence_mult = min(float(cfg.get("max_defence_multiplier", 1.3)),
                       1 + float(cfg.get("defence_weight", 0.35)) * def_loss)
    return AbsenceEffect(attack_mult, defence_mult, key, len(injuries), known=True)
