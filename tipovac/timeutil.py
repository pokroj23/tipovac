"""Pomocné funkce pro časy (vše interně v UTC)."""
from __future__ import annotations

import pandas as pd


def to_utc(value) -> pd.Timestamp:
    """Převede datum/čas/řetězec na timezone-aware pd.Timestamp v UTC (naivní = UTC)."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
