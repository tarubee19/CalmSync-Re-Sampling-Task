"""Small LSTM regressor on raw Fp1/Fp2, trained at 160 Hz only."""
from __future__ import annotations

import copy
import os
import random

import numpy as np
import pandas as pd
import torch
from torch import nn


def seed_all(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


class FocusLSTM(nn.Module):
    """[batch, time, 2] -> Focus 0..100. Mean pooling over time, so any sequence length works."""

    def __init__(self, hidden=64, layers=2, dropout=0.2, head=32):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, head), nn.ReLU(), nn.Linear(head, 1))

    def forward(self, x):
        h, _ = self.lstm(x)
        pooled = torch.cat([h.mean(1), h.std(1)], dim=1)
        return 100.0 * torch.sigmoid(self.head(pooled)).squeeze(1)


def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One mean and SD per channel over the training windows (windows x 2 x samples)."""
    return x.mean(axis=(0, 2), dtype=np.float64), x.std(axis=(0, 2), dtype=np.float64)


def prepare(x: np.ndarray, mean, std) -> torch.Tensor:
    z = (x - np.asarray(mean, np.float32)[None, :, None]) / np.asarray(std, np.float32)[None, :, None]
    return torch.from_numpy(np.ascontiguousarray(z.transpose(0, 2, 1), dtype=np.float32))


@torch.no_grad()
def predict(model, x: torch.Tensor, batch=512) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    return np.concatenate([model(x[i:i + batch].to(dev)).cpu().numpy() for i in range(0, len(x), batch)])


def train(x_tr, y_tr, x_va, y_va, cfg: dict, device: str, log=print, state_path=None):
    """Early stopping on validation MAE. Returns (best model, history)."""
    t, seed = cfg["train"], cfg["seed"]
    seed_all(seed)
    model = FocusLSTM(**cfg["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    loss_fn = nn.HuberLoss(delta=t["huber_delta"])
    y_tr_t = torch.as_tensor(y_tr, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, hist = np.inf, None, 0, []
    start = 1
    if state_path is not None and os.path.exists(state_path):          # resume after a lost runtime
        s = torch.load(state_path, map_location="cpu", weights_only=False)
        if s["n_train"] == len(x_tr):
            model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); gen.set_state(s["gen"])
            torch.set_rng_state(s["rng"])
            if device == "cuda":
                torch.cuda.set_rng_state(s["cuda_rng"])
            best, best_state, wait, hist = s["best"], s["best_state"], s["wait"], s["hist"]
            start = s["epoch"] + 1
            log(f"resumed after epoch {s['epoch']}")
    for epoch in range(start, t["max_epochs"] + 1):
        if wait >= t["patience"]:
            break
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x_tr), generator=gen).split(t["batch"]):
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx].to(device)), y_tr_t[idx].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            total += loss.item() * len(idx)
        pv = predict(model, x_va)
        va_loss = loss_fn(torch.from_numpy(pv), torch.as_tensor(y_va, dtype=torch.float32)).item()
        va_mae = float(np.mean(np.abs(pv - y_va)))
        hist.append({"epoch": epoch, "train_loss": total / len(x_tr), "val_loss": va_loss, "val_mae": va_mae})
        log(f"epoch {epoch}: train {total / len(x_tr):.3f}  val {va_loss:.3f}  val MAE {va_mae:.3f}")
        if va_mae < best - 1e-3:
            best, best_state, wait = va_mae, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if state_path is not None:                                    # saved after every epoch
            torch.save({"n_train": len(x_tr), "epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                        "gen": gen.get_state(), "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                        "best": best, "best_state": best_state, "wait": wait, "hist": hist}, f"{state_path}.tmp")
            os.replace(f"{state_path}.tmp", state_path)
            pd.DataFrame(hist).to_csv(os.path.join(os.path.dirname(state_path), "training_history.csv"), index=False)
    model.load_state_dict(best_state)
    return model, hist
