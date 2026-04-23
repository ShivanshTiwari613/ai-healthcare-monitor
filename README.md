# ai-healthcare-monitor

**Intelligent Healthcare Monitoring System using Neural Networks and Fuzzy Inference.**

Complex Engineering Problem #3 — Computational Intelligence, Pattern Recognition and Learning (22CSH/ITH-463).

## What it does

Ingests a noisy, possibly incomplete stream of physiological vitals (HR, SpO2, systolic/diastolic BP, temperature, respiratory rate) for one or many simulated patients, and produces per-patient risk decisions (`normal` / `watch` / `critical`) by combining:

- an **LSTM** trained on temporal vitals windows (learns patterns from data), and
- a **Mamdani fuzzy inference engine** encoding clinical rules (encodes expert knowledge).

The hybrid output gives a calibrated risk score with the fired fuzzy rules returned alongside, so each alert is traceable to either the NN signal or a specific clinical rule.

## How it handles uncertain + noisy data

| Problem                        | Handled by                                               |
|--------------------------------|----------------------------------------------------------|
| Sensor noise / spikes          | `preprocessing.filters.rolling_median` + `moving_average`|
| Missing samples (dropouts)     | `preprocessing.imputer.impute` (ffill → interpolate → mean) |
| Out-of-range artefacts         | `preprocessing.filters.clip_to_physiological`            |
| Ambiguity between data + rules | fuzzy consequent with overlapping membership functions   |
| Noisy NN output                | fuzzy arbitration downweights isolated NN spikes         |

## Architecture

```
 vitals stream  ──▶  preprocessing  ──▶  sliding window  ──▶  LSTM  ──▶  nn_score
                                                              │
    last sample's raw HR / SpO2 / Temp  ─────────────────────┐│
                                                             ▼▼
                                                    Mamdani fuzzy engine
                                                             │
                                                             ▼
                                            HybridDecision (level, score, reason)
                                                             │
                                                             ▼
                                              SQLite AlertStore (watch/critical)
```

## Module map

```
src/
├── config.py              clinical ranges, LSTM/sim hyperparams, paths
├── data/
│   ├── schema.py          VitalsSample dataclass
│   ├── simulator.py       noise + anomaly-event generator
│   └── loader.py          CSV reader + patient-level train/val split
├── preprocessing/
│   ├── filters.py         rolling median, moving avg, physiological clip
│   ├── imputer.py         gap-aware missing-value filler
│   └── windowing.py       sliding windows + z-score normalizer
├── models/
│   ├── lstm_risk.py       LSTMRisk model + train/save/load/predict_proba
│   └── fuzzy_engine.py    Mamdani rule base over HR, SpO2, Temp, NN score
├── decision/
│   └── hybrid_engine.py   orchestrates LSTM + fuzzy into a HybridDecision
├── monitoring/
│   ├── patient.py         per-patient rolling buffer
│   └── multi_patient.py   manages N patients in parallel
├── alerts/
│   ├── levels.py          RiskLevel enum
│   └── store.py           SQLite alert log with history queries
└── cli/
    ├── train.py           LSTM training entry point
    └── simulate.py        live multi-patient monitoring entry point
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

```bash
# 1. Generate a reproducible training dataset (or drop your own CSV in data/raw/)
python scripts/generate_sample_dataset.py --patients 30 --duration 1800

# 2. Train the LSTM (saves weights to weights/lstm_risk.pt)
python -m src.cli.train --epochs 15

# 3. Run live multi-patient monitoring
python -m src.cli.simulate --patients 5 --duration 180
```

## Using a real dataset

The loader expects a CSV with columns `patient_id, t, hr, spo2, sys_bp, dia_bp, temp, resp_rate, label`. See `data/raw/README.md` for the schema and pointers to free open datasets (PhysioNet, UCI MHEALTH, Kaggle vitals).

## Notebooks

| Notebook                          | Purpose                                          |
|-----------------------------------|--------------------------------------------------|
| `notebooks/01_eda.ipynb`          | distributions, clinical bands, patient traces    |
| `notebooks/02_train_lstm.ipynb`   | full training pipeline with loss/accuracy plots  |
| `notebooks/03_evaluate.ipynb`     | confusion matrix, ROC-AUC, hybrid level breakdown|

## Tests

```bash
pytest -q
```

## Configuration

All tunable knobs live in `src/config.py`:

- `CLINICAL_RANGES` — per-vital normal/critical bands
- `LSTMConfig` — hidden size, window size, stride, epochs, lr
- `SimulatorConfig` — per-feature noise std, dropout probability, spike probability

## Problem statement coverage

| Requirement                                             | Where                                                            |
|---------------------------------------------------------|------------------------------------------------------------------|
| Real-time patient monitoring                            | `monitoring.multi_patient.MultiPatientMonitor.tick`              |
| Neural networks                                         | `models.lstm_risk.LSTMRisk` (2-layer LSTM + MLP head)            |
| Fuzzy inference                                         | `models.fuzzy_engine.FuzzyRiskEngine` (Mamdani, 12 rules)        |
| Early risk detection                                    | sliding-window LSTM scores escalated by fuzzy clinical rules     |
| Handling uncertain + noisy data                         | preprocessing stack + fuzzy overlap + dropout-tolerant imputer   |
