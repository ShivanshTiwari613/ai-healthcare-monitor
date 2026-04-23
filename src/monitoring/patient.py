from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque

import numpy as np
import pandas as pd

from src.config import FEATURES, LSTM
from src.data.schema import VitalsSample
from src.decision.hybrid_engine import HybridDecision, HybridEngine
from src.preprocessing.filters import clip_to_physiological, rolling_median
from src.preprocessing.imputer import impute


@dataclass
class PatientMonitor:
    patient_id: str
    engine: HybridEngine
    window_size: int = LSTM.window_size
    buffer: Deque[VitalsSample] = field(default_factory=deque)
    last_decision: HybridDecision | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.buffer, deque):
            self.buffer = deque(self.buffer, maxlen=self.window_size)
        else:
            self.buffer = deque(self.buffer, maxlen=self.window_size)

    def ingest(self, sample: VitalsSample) -> HybridDecision | None:
        self.buffer.append(sample)
        if len(self.buffer) < self.window_size:
            return None
        window = self._prepare_window()
        decision = self.engine.decide(window)
        self.last_decision = decision
        return decision

    def _prepare_window(self) -> np.ndarray:
        df = pd.DataFrame([s.to_dict() for s in self.buffer])
        df = impute(df)
        df = rolling_median(df, kernel=3)
        df = clip_to_physiological(df)
        return df[list(FEATURES)].to_numpy(dtype=np.float32)
