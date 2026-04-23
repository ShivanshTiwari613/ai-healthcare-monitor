from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
WEIGHTS_DIR = ROOT / "weights"
ALERTS_DB = ROOT / "alerts.db"

FEATURES = ("hr", "spo2", "sys_bp", "dia_bp", "temp", "resp_rate")


@dataclass(frozen=True)
class ClinicalRange:
    low: float
    high: float
    critical_low: float
    critical_high: float


# Adult clinical reference ranges.
CLINICAL_RANGES: dict[str, ClinicalRange] = {
    "hr":        ClinicalRange(low=60,  high=100, critical_low=40,  critical_high=140),
    "spo2":      ClinicalRange(low=95,  high=100, critical_low=85,  critical_high=100),
    "sys_bp":    ClinicalRange(low=90,  high=130, critical_low=70,  critical_high=180),
    "dia_bp":    ClinicalRange(low=60,  high=85,  critical_low=40,  critical_high=120),
    "temp":      ClinicalRange(low=36.1, high=37.5, critical_low=34.0, critical_high=40.0),
    "resp_rate": ClinicalRange(low=12,  high=20,  critical_low=8,   critical_high=30),
}


@dataclass
class LSTMConfig:
    input_size: int = len(FEATURES)
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    bidirectional: bool = False
    window_size: int = 30
    stride: int = 5
    lr: float = 1e-3
    batch_size: int = 64
    epochs: int = 15
    weights_file: str = "lstm_risk.pt"


@dataclass
class SimulatorConfig:
    sample_hz: float = 1.0
    noise_std: dict[str, float] = field(default_factory=lambda: {
        "hr": 1.5, "spo2": 0.5, "sys_bp": 2.0,
        "dia_bp": 1.5, "temp": 0.1, "resp_rate": 0.8,
    })
    dropout_prob: float = 0.01
    spike_prob: float = 0.005


LSTM = LSTMConfig()
SIM = SimulatorConfig()
