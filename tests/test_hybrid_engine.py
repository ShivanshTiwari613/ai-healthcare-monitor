from __future__ import annotations

import numpy as np

from src.config import FEATURES, LSTM
from src.decision.hybrid_engine import HybridEngine
from src.models.lstm_risk import LSTMRisk
from src.preprocessing.windowing import Normalizer


def _make_engine() -> HybridEngine:
    model = LSTMRisk()
    model.eval()
    normalizer = Normalizer()
    normalizer.mean = np.zeros(len(FEATURES), dtype=np.float32)
    normalizer.std = np.ones(len(FEATURES), dtype=np.float32)
    return HybridEngine(model=model, normalizer=normalizer)


def test_hybrid_returns_valid_level_for_normal_window():
    engine = _make_engine()
    window = np.tile(np.array([75, 98, 118, 76, 36.8, 16], dtype=np.float32), (LSTM.window_size, 1))
    d = engine.decide(window)
    assert d.level in ("normal", "watch", "critical")
    assert 0.0 <= d.nn_score <= 1.0
    assert 0.0 <= d.fuzzy_score <= 1.0


def test_hybrid_rejects_wrong_shape():
    engine = _make_engine()
    bad = np.zeros((LSTM.window_size, len(FEATURES) - 1), dtype=np.float32)
    try:
        engine.decide(bad)
    except ValueError:
        return
    raise AssertionError("expected ValueError for wrong feature count")


def test_hybrid_escalates_on_critical_vitals():
    engine = _make_engine()
    window = np.tile(np.array([140, 82, 90, 55, 39.5, 28], dtype=np.float32), (LSTM.window_size, 1))
    d = engine.decide(window)
    assert d.level in ("watch", "critical")
