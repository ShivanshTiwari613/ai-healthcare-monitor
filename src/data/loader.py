from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_RAW, FEATURES
from src.data.schema import VitalsSample

REQUIRED_COLUMNS = ("patient_id", "t", *FEATURES, "label")


def load_csv(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else DATA_RAW / "vitals_dataset.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Vitals CSV not found at {path}. "
            f"Run `python scripts/generate_sample_dataset.py` or drop your own CSV."
        )
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}. Required: {REQUIRED_COLUMNS}")
    return df[list(REQUIRED_COLUMNS)]


def iter_samples(df: pd.DataFrame):
    for row in df.to_dict(orient="records"):
        yield VitalsSample.from_row(row)


def train_val_split(
    df: pd.DataFrame,
    val_frac: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    patients = list(df["patient_id"].unique())
    rng.shuffle(patients)
    n_val = max(1, int(len(patients) * val_frac))
    val_ids = set(patients[:n_val])
    val = df[df["patient_id"].isin(val_ids)].reset_index(drop=True)
    train = df[~df["patient_id"].isin(val_ids)].reset_index(drop=True)
    return train, val
