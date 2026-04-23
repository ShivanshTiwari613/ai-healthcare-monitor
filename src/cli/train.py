from __future__ import annotations

import argparse
from pathlib import Path

from src.config import LSTM, WEIGHTS_DIR
from src.data.loader import load_csv, train_val_split
from src.models.lstm_risk import save, train_model
from src.preprocessing.filters import clip_to_physiological, rolling_median
from src.preprocessing.imputer import impute
from src.preprocessing.windowing import Normalizer, make_windows


def main():
    ap = argparse.ArgumentParser(description="Train the LSTM risk model on a vitals CSV.")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=LSTM.epochs)
    ap.add_argument("--window", type=int, default=LSTM.window_size)
    ap.add_argument("--stride", type=int, default=LSTM.stride)
    ap.add_argument("--out", type=Path, default=WEIGHTS_DIR / LSTM.weights_file)
    args = ap.parse_args()

    LSTM.epochs = args.epochs
    LSTM.window_size = args.window
    LSTM.stride = args.stride

    print(f"loading CSV from {args.csv or 'default location'}")
    df = load_csv(args.csv)
    print(f"  samples: {len(df):,}  patients: {df['patient_id'].nunique()}")

    print("preprocessing (impute -> median filter -> clip)")
    df = impute(df)
    df = rolling_median(df, kernel=5)
    df = clip_to_physiological(df)

    train_df, val_df = train_val_split(df)
    print(f"  train patients: {train_df['patient_id'].nunique()}  val patients: {val_df['patient_id'].nunique()}")

    X_tr, y_tr, _ = make_windows(train_df, window=LSTM.window_size, stride=LSTM.stride)
    X_val, y_val, _ = make_windows(val_df, window=LSTM.window_size, stride=LSTM.stride)
    print(f"  windows: train={len(X_tr):,}  val={len(X_val):,}  positive rate train={(y_tr==1).mean():.3f}")

    normalizer = Normalizer().fit(X_tr)
    X_tr = normalizer.transform(X_tr)
    X_val = normalizer.transform(X_val) if len(X_val) else X_val

    model, history = train_model(X_tr, y_tr, X_val, y_val, cfg=LSTM)
    path = save(model, normalizer, args.out)
    print(f"saved weights to {path}")
    if history["val_acc"]:
        print(f"final val acc: {history['val_acc'][-1]:.3f}")


if __name__ == "__main__":
    main()
