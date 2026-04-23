"""Generate a reproducible multi-patient vitals CSV for training.

Each patient gets a unique baseline and random anomaly events. The output matches
the schema expected by `src.data.loader` and is suitable for LSTM training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_RAW
from src.data.simulator import VitalsSimulator, default_events


def build(n_patients: int, duration: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    for i in range(n_patients):
        pid = f"p{i:03d}"
        baseline = {
            "hr": float(rng.normal(75, 6)),
            "spo2": float(rng.normal(97.5, 0.8)),
            "sys_bp": float(rng.normal(118, 6)),
            "dia_bp": float(rng.normal(76, 4)),
            "temp": float(rng.normal(36.8, 0.15)),
            "resp_rate": float(rng.normal(16, 1.2)),
        }
        sim = VitalsSimulator(
            patient_id=pid,
            baseline=baseline,
            events=default_events(seed=seed + i),
            seed=seed + i,
        )
        frames.append(sim.to_dataframe(duration=duration))
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=30)
    ap.add_argument("--duration", type=float, default=1800.0, help="seconds per patient")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DATA_RAW / "vitals_dataset.csv")
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = build(args.patients, args.duration, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} samples across {args.patients} patients to {args.out}")


if __name__ == "__main__":
    main()
