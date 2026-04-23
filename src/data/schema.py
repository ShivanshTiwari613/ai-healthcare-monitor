from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

from src.config import FEATURES


@dataclass
class VitalsSample:
    patient_id: str
    t: float
    hr: float
    spo2: float
    sys_bp: float
    dia_bp: float
    temp: float
    resp_rate: float
    label: int | None = None

    def to_vector(self) -> np.ndarray:
        return np.array([getattr(self, f) for f in FEATURES], dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "VitalsSample":
        return cls(
            patient_id=str(row.get("patient_id", "p0")),
            t=float(row.get("t", 0.0)),
            hr=float(row["hr"]),
            spo2=float(row["spo2"]),
            sys_bp=float(row["sys_bp"]),
            dia_bp=float(row["dia_bp"]),
            temp=float(row["temp"]),
            resp_rate=float(row["resp_rate"]),
            label=int(row["label"]) if row.get("label") is not None and not _is_nan(row["label"]) else None,
        )


def _is_nan(x: Any) -> bool:
    try:
        return bool(np.isnan(x))
    except (TypeError, ValueError):
        return False
