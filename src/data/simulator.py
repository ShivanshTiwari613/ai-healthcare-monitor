from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal

import numpy as np
import pandas as pd

from src.config import FEATURES, SIM
from src.data.schema import VitalsSample

EventKind = Literal["fever", "hypoxia", "tachycardia", "hypotension", "bradycardia"]


@dataclass
class Event:
    kind: EventKind
    start: float
    duration: float

    def active(self, t: float) -> bool:
        return self.start <= t < self.start + self.duration


_BASELINES = {
    "hr": 75.0, "spo2": 98.0, "sys_bp": 118.0,
    "dia_bp": 76.0, "temp": 36.8, "resp_rate": 16.0,
}

_EVENT_OFFSETS: dict[EventKind, dict[str, float]] = {
    "fever":       {"temp": 2.5,  "hr": 15.0, "resp_rate": 4.0},
    "hypoxia":     {"spo2": -8.0, "hr": 20.0, "resp_rate": 6.0},
    "tachycardia": {"hr": 45.0,   "sys_bp": 8.0},
    "hypotension": {"sys_bp": -30.0, "dia_bp": -20.0, "hr": 15.0},
    "bradycardia": {"hr": -25.0},
}


class VitalsSimulator:
    """Deterministic + stochastic vitals generator for a single patient."""

    def __init__(
        self,
        patient_id: str = "p0",
        baseline: dict[str, float] | None = None,
        events: list[Event] | None = None,
        seed: int | None = None,
    ):
        self.patient_id = patient_id
        self.baseline = {**_BASELINES, **(baseline or {})}
        self.events = events or []
        self.rng = np.random.default_rng(seed)

    def inject(self, kind: EventKind, start: float, duration: float) -> "VitalsSimulator":
        self.events.append(Event(kind, start, duration))
        return self

    def _active_offsets(self, t: float) -> dict[str, float]:
        offsets: dict[str, float] = {f: 0.0 for f in FEATURES}
        for ev in self.events:
            if ev.active(t):
                for f, delta in _EVENT_OFFSETS[ev.kind].items():
                    offsets[f] += delta
        return offsets

    def _is_anomalous(self, t: float) -> bool:
        return any(ev.active(t) for ev in self.events)

    def sample(self, t: float) -> VitalsSample:
        offsets = self._active_offsets(t)
        values = {}
        for f in FEATURES:
            mean = self.baseline[f] + offsets[f]
            noise = self.rng.normal(0.0, SIM.noise_std[f])
            if self.rng.random() < SIM.spike_prob:
                noise += self.rng.normal(0.0, SIM.noise_std[f] * 6.0)
            v = mean + noise
            if self.rng.random() < SIM.dropout_prob:
                v = float("nan")
            values[f] = v
        values["spo2"] = min(100.0, values["spo2"]) if not np.isnan(values["spo2"]) else values["spo2"]
        return VitalsSample(
            patient_id=self.patient_id,
            t=t,
            label=1 if self._is_anomalous(t) else 0,
            **values,
        )

    def stream(self, duration: float, hz: float = SIM.sample_hz) -> Iterator[VitalsSample]:
        n = int(duration * hz)
        dt = 1.0 / hz
        for i in range(n):
            yield self.sample(i * dt)

    def to_dataframe(self, duration: float, hz: float = SIM.sample_hz) -> pd.DataFrame:
        rows = [s.to_dict() for s in self.stream(duration, hz)]
        return pd.DataFrame(rows)


def default_events(seed: int = 0) -> list[Event]:
    rng = np.random.default_rng(seed)
    kinds: list[EventKind] = ["fever", "hypoxia", "tachycardia", "hypotension", "bradycardia"]
    events: list[Event] = []
    t = 60.0
    while t < 1800.0:
        kind = kinds[int(rng.integers(0, len(kinds)))]
        duration = float(rng.uniform(20.0, 90.0))
        events.append(Event(kind, start=t, duration=duration))
        t += duration + float(rng.uniform(60.0, 240.0))
    return events
