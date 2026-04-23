from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import LSTM, WEIGHTS_DIR
from src.preprocessing.windowing import Normalizer


class LSTMRisk(nn.Module):
    def __init__(self, cfg=LSTM):
        super().__init__()
        self.cfg = cfg
        self.lstm = nn.LSTM(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=cfg.bidirectional,
        )
        out_dim = cfg.hidden_size * (2 if cfg.bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(out_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    cfg=LSTM,
    verbose: bool = True,
) -> tuple[LSTMRisk, dict]:
    device = _device()
    model = LSTMRisk(cfg).to(device)

    pos_weight = torch.tensor([max(1.0, float((y_train == 0).sum()) / max(1, float((y_train == 1).sum())))], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32)))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        n = 0
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
            n += xb.size(0)
        train_loss = total / max(1, n)
        history["train_loss"].append(train_loss)

        if X_val is not None and y_val is not None and len(X_val):
            val_loss, val_acc = _evaluate(model, X_val, y_val, loss_fn, device)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            if verbose:
                print(f"epoch {epoch+1:02d}  train={train_loss:.4f}  val={val_loss:.4f}  acc={val_acc:.3f}")
        elif verbose:
            print(f"epoch {epoch+1:02d}  train={train_loss:.4f}")

    return model, history


def _evaluate(model: LSTMRisk, X: np.ndarray, y: np.ndarray, loss_fn, device) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X).to(device)
        yb = torch.from_numpy(y.astype(np.float32)).to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb).item()
        preds = (torch.sigmoid(logits) >= 0.5).long().cpu().numpy()
        acc = float((preds == y).mean())
    return loss, acc


def save(model: LSTMRisk, normalizer: Normalizer, path: str | Path | None = None) -> Path:
    path = Path(path) if path else WEIGHTS_DIR / LSTM.weights_file
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "cfg": model.cfg.__dict__,
        "normalizer": normalizer.state(),
    }, path)
    return path


def load(path: str | Path | None = None) -> tuple[LSTMRisk, Normalizer]:
    path = Path(path) if path else WEIGHTS_DIR / LSTM.weights_file
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = LSTM.__class__(**blob["cfg"])
    model = LSTMRisk(cfg)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    normalizer = Normalizer.from_state(blob["normalizer"])
    return model, normalizer


@torch.no_grad()
def predict_proba(model: LSTMRisk, X: np.ndarray) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    xb = torch.from_numpy(X.astype(np.float32)).to(device)
    return torch.sigmoid(model(xb)).cpu().numpy()
