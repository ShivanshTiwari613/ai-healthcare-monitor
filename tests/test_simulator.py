from __future__ import annotations

import numpy as np

from src.config import FEATURES
from src.data.simulator import VitalsSimulator


def test_simulator_deterministic_with_seed():
    a = VitalsSimulator(seed=0).to_dataframe(duration=10)
    b = VitalsSimulator(seed=0).to_dataframe(duration=10)
    assert (a.drop(columns=["patient_id"]).fillna(-1).values == b.drop(columns=["patient_id"]).fillna(-1).values).all()


def test_injected_event_marks_labels():
    sim = VitalsSimulator(seed=1).inject("fever", start=5.0, duration=10.0)
    df = sim.to_dataframe(duration=30)
    during = df[(df.t >= 5) & (df.t < 15)]
    before = df[df.t < 5]
    assert during.label.mean() == 1.0
    assert before.label.mean() == 0.0


def test_values_in_physiological_range():
    df = VitalsSimulator(seed=2).to_dataframe(duration=120)
    for f in FEATURES:
        series = df[f].dropna()
        assert series.between(20, 250).all(), f"{f} went wildly out of range"


def test_nan_dropouts_occur():
    sim = VitalsSimulator(seed=3)
    df = sim.to_dataframe(duration=600)
    assert df[list(FEATURES)].isna().any().any(), "simulator should occasionally drop samples"
