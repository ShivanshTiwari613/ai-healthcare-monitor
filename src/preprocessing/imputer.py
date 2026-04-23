from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURES


def impute(df: pd.DataFrame, columns: tuple[str, ...] = FEATURES, max_gap: int = 10) -> pd.DataFrame:
    """Forward-fill short gaps, then interpolate, then mean-fill any residue."""
    out = df.copy()
    if "patient_id" in out.columns:
        grouped = out.groupby("patient_id", group_keys=False)
        out = grouped.apply(lambda g: _impute_group(g, columns, max_gap))
        return out.reset_index(drop=True)
    return _impute_group(out, columns, max_gap)


def _impute_group(g: pd.DataFrame, columns: tuple[str, ...], max_gap: int) -> pd.DataFrame:
    g = g.copy()
    for c in columns:
        if c not in g.columns:
            continue
        s = g[c]
        s = s.ffill(limit=max_gap).bfill(limit=max_gap)
        s = s.interpolate(limit_direction="both")
        if s.isna().any():
            s = s.fillna(s.mean() if not np.isnan(s.mean()) else 0.0)
        g[c] = s
    return g
