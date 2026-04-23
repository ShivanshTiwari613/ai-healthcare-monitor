# data/raw

Place your vitals CSV here as `vitals_dataset.csv`.

## Schema

| column       | unit  | description                     |
|--------------|-------|---------------------------------|
| patient_id   | str   | unique per patient              |
| t            | sec   | seconds since start of record   |
| hr           | bpm   | heart rate                      |
| spo2         | %     | oxygen saturation               |
| sys_bp       | mmHg  | systolic blood pressure         |
| dia_bp       | mmHg  | diastolic blood pressure        |
| temp         | degC  | body temperature                |
| resp_rate    | /min  | respiratory rate                |
| label        | 0/1   | 1 if sample is during anomaly   |

## Quick start

Use the bundled generator to create a reproducible dataset:

```bash
python scripts/generate_sample_dataset.py --patients 30 --duration 1800
```

## Using a real open dataset

Any free source that provides continuous multivariate vitals works. Map the
columns into the schema above and save as `vitals_dataset.csv`. Examples:

- **PhysioNet** — https://physionet.org (MIMIC-III Waveform, BIDMC PPG & Respiration)
- **UCI ML Repo** — MHEALTH, Wearable Stress
- **Kaggle** — "Human Vital Signs Dataset"

The loader validates the schema and raises if any column is missing.
