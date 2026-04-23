from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import FEATURES
from src.models.fuzzy_engine import FuzzyRiskEngine
from src.models.lstm_risk import LSTMRisk, load, predict_proba
from src.preprocessing.windowing import Normalizer


@dataclass
class HybridDecision:
    nn_score: float
    fuzzy_score: float
    level: str
    fired_rules: list[str]
    reason: str

    def to_dict(self) -> dict:
        return {
            "nn_score": self.nn_score,
            "fuzzy_score": self.fuzzy_score,
            "level": self.level,
            "fired_rules": self.fired_rules,
            "reason": self.reason,
        }


class HybridEngine:
    """End-to-end risk pipeline: LSTM confidence + fuzzy rule arbitration."""

    def __init__(self, model: LSTMRisk, normalizer: Normalizer, fuzzy: FuzzyRiskEngine | None = None):
        self.model = model
        self.normalizer = normalizer
        self.fuzzy = fuzzy or FuzzyRiskEngine()

    @classmethod
    def from_weights(cls, path: str | Path | None = None) -> "HybridEngine":
        model, normalizer = load(path)
        return cls(model, normalizer)

    def nn_score_for(self, window: np.ndarray) -> float:
        if window.ndim == 2:
            window = window[None, ...]
        normalized = self.normalizer.transform(window.astype(np.float32))
        return float(predict_proba(self.model, normalized)[0])

    def decide(self, window: np.ndarray) -> HybridDecision:
        if window.ndim != 2 or window.shape[1] != len(FEATURES):
            raise ValueError(f"window must be (T, {len(FEATURES)}), got {window.shape}")

        nn_score = self.nn_score_for(window)
        last = window[-1]
        hr, spo2, _sys, _dia, temp, _rr = last.tolist()
        fuzzy_out = self.fuzzy.evaluate(hr=hr, spo2=spo2, temp=temp, nn_score=nn_score)

        return HybridDecision(
            nn_score=nn_score,
            fuzzy_score=fuzzy_out.score,
            level=fuzzy_out.level,
            fired_rules=fuzzy_out.fired_rules,
            reason=self._reason(nn_score, fuzzy_out.score, fuzzy_out.level, fuzzy_out.fired_rules),
        )

    @staticmethod
    def _reason(nn_score: float, fuzzy_score: float, level: str, fired: list[str]) -> str:
        if level == "normal":
            return f"vitals stable (nn={nn_score:.2f}, fuzzy={fuzzy_score:.2f})"
        trigger = ", ".join(fired) if fired else "elevated NN signal"
        return f"{level.upper()} — {trigger} (nn={nn_score:.2f}, fuzzy={fuzzy_score:.2f})"
