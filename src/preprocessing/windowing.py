from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURES, LSTM


def make_windows(
    df: pd.DataFrame,
    window: int = LSTM.window_size,
    stride: int = LSTM.stride,
    features: tuple[str, ...] = FEATURES,
    label_col: str = "label",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, patient_ids) where X is (N, window, F) and y is (N,)."""
    xs: list[np.ndarray] = []
    ys: list[int] = []
    pids: list[str] = []
    for pid, g in df.groupby("patient_id", sort=False):
        arr = g[list(features)].to_numpy(dtype=np.float32)
        labels = g[label_col].to_numpy(dtype=np.int64) if label_col in g else np.zeros(len(g), dtype=np.int64)
        for start in range(0, len(arr) - window + 1, stride):
            end = start + window
            xs.append(arr[start:end])
            ys.append(int(labels[end - 1]))
            pids.append(str(pid))
    if not xs:
        return (
            np.empty((0, window, len(features)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=object),
        )
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(pids)


class Normalizer:
    """Per-feature z-score. Fit on train, apply on val/stream."""

    def __init__(self):
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Normalizer":
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = flat.std(axis=0) + 1e-6
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None, "Normalizer not fit"
        return (X - self.mean) / self.std

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "Normalizer":
        n = cls()
        n.mean = np.asarray(state["mean"], dtype=np.float32)
        n.std = np.asarray(state["std"], dtype=np.float32)
        return n
