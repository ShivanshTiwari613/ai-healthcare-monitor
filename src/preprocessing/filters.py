from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import medfilt

from src.config import FEATURES


def rolling_median(df: pd.DataFrame, kernel: int = 5, columns: tuple[str, ...] = FEATURES) -> pd.DataFrame:
    out = df.copy()
    k = kernel if kernel % 2 == 1 else kernel + 1
    for c in columns:
        if c in out.columns:
            arr = out[c].to_numpy(dtype=np.float64)
            mask = np.isnan(arr)
            # medfilt does not tolerate NaN; interpolate first, filter, then restore NaNs.
            if mask.any():
                arr = pd.Series(arr).interpolate(limit_direction="both").to_numpy()
            out[c] = medfilt(arr, kernel_size=k)
            if mask.any():
                out.loc[mask, c] = np.nan
    return out


def moving_average(df: pd.DataFrame, window: int = 5, columns: tuple[str, ...] = FEATURES) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        if c in out.columns:
            out[c] = out[c].rolling(window=window, min_periods=1, center=True).mean()
    return out


def clip_to_physiological(df: pd.DataFrame) -> pd.DataFrame:
    bounds = {
        "hr": (20, 220), "spo2": (50, 100), "sys_bp": (50, 250),
        "dia_bp": (30, 150), "temp": (30.0, 43.0), "resp_rate": (4, 60),
    }
    out = df.copy()
    for c, (lo, hi) in bounds.items():
        if c in out.columns:
            out[c] = out[c].clip(lower=lo, upper=hi)
    return out
