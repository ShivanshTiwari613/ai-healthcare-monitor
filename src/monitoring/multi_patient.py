from __future__ import annotations

from dataclasses import dataclass, field

from src.data.simulator import VitalsSimulator
from src.decision.hybrid_engine import HybridDecision, HybridEngine
from src.monitoring.patient import PatientMonitor


@dataclass
class PatientTrack:
    monitor: PatientMonitor
    simulator: VitalsSimulator


class MultiPatientMonitor:
    def __init__(self, engine: HybridEngine):
        self.engine = engine
        self.tracks: dict[str, PatientTrack] = {}
        self.t: float = 0.0

    def add(self, simulator: VitalsSimulator) -> None:
        pid = simulator.patient_id
        self.tracks[pid] = PatientTrack(
            monitor=PatientMonitor(patient_id=pid, engine=self.engine),
            simulator=simulator,
        )

    def tick(self, dt: float = 1.0) -> dict[str, HybridDecision | None]:
        results: dict[str, HybridDecision | None] = {}
        for pid, track in self.tracks.items():
            sample = track.simulator.sample(self.t)
            results[pid] = track.monitor.ingest(sample)
        self.t += dt
        return results

    def snapshot(self) -> list[dict]:
        rows = []
        for pid, track in self.tracks.items():
            d = track.monitor.last_decision
            rows.append({
                "patient_id": pid,
                "t": self.t,
                "level": d.level if d else "warming_up",
                "nn_score": d.nn_score if d else None,
                "fuzzy_score": d.fuzzy_score if d else None,
                "reason": d.reason if d else "buffering window",
            })
        return rows
