"""Tier 2 Model: PyTorch Hybrid ECM + GRU sequence model.

Takes sliding windows of config-normalized causal features (shape [B, T, F])
and predicts:
  - voltage_V residual (Huber loss) added to last-step ECM voltage
  - soc residual       (MSE loss)   added to last-step ECM SoC
  - temp_C residual    (MSE loss)   added to last-step ECM temperature
  - soh                (MSE loss)   bounded to [0, 1] via sigmoid
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config_loader import get_project_root, get_window_length, load_config
from src.data_pipeline import FEATURE_COLUMNS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HybridECMGRU(nn.Module):
    """Lightweight GRU residual model designed for clean ONNX export."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 48,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 4),  # [d_voltage_norm, d_soc, d_temp_norm, soh_logit]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last = out[:, -1, :]
        raw = self.head(last)
        # Keep residuals unconstrained; bound SoH prediction to (0, 1)
        residuals = raw[:, :3]
        soh = torch.sigmoid(raw[:, 3:4])
        return torch.cat([residuals, soh], dim=1)


def build_sliding_windows(
    df: pd.DataFrame,
    window_len: int,
    norm: Dict[str, float],
    stride: int = 1,
    include_meta: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[pd.DataFrame]]:
    """Build per-run causal sliding windows (padded at run start by repeating row 0).

    Repeating row 0 at the start of each run ensures predictions exist from t=0 and
    matches real-time ring-buffer initialization inside BatteryDigitalTwin!
    """
    v_span = float(norm["v_span"])
    t_span = float(norm["temp_span"])

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    ecm_base_list: List[np.ndarray] = []
    meta_parts: List[pd.DataFrame] = []

    for _, g in df.groupby("run_id", sort=True):
        g = g.sort_values("timestamp_s").reset_index(drop=True)
        feats = g[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        n = len(g)

        # Left-pad by repeating first sample so window covers t=0 identically to live twin
        pad = np.repeat(feats[:1], repeats=window_len - 1, axis=0)
        padded = np.concatenate([pad, feats], axis=0)

        idx = np.arange(0, n, stride)
        # Build [len(idx), window_len, F]
        windows = np.stack([padded[i : i + window_len] for i in idx], axis=0)

        v_res = (g["voltage_V"].to_numpy(dtype=np.float32)[idx] - g["ecm_voltage_V"].to_numpy(dtype=np.float32)[idx]) / v_span
        soc_res = g["soc"].to_numpy(dtype=np.float32)[idx] - g["ecm_soc"].to_numpy(dtype=np.float32)[idx]
        t_res = (g["temp_C"].to_numpy(dtype=np.float32)[idx] - g["ecm_temp_C"].to_numpy(dtype=np.float32)[idx]) / t_span
        soh_t = g["soh"].to_numpy(dtype=np.float32)[idx]
        y = np.stack([v_res, soc_res, t_res, soh_t], axis=1)

        ecm_base = np.stack(
            [
                g["ecm_voltage_V"].to_numpy(dtype=np.float32)[idx],
                g["ecm_soc"].to_numpy(dtype=np.float32)[idx],
                g["ecm_temp_C"].to_numpy(dtype=np.float32)[idx],
            ],
            axis=1,
        )

        X_list.append(windows)
        y_list.append(y)
        ecm_base_list.append(ecm_base)
        if include_meta:
            meta_parts.append(
                g.iloc[idx][
                    ["run_id", "timestamp_s", "voltage_V", "current_A", "soc", "temp_C", "soh", "cycle_count", "r0_ratio_run"]
                ].copy()
            )

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    ecm_base = np.concatenate(ecm_base_list, axis=0)
    meta_df = pd.concat(meta_parts, ignore_index=True) if include_meta else None
    return X, y, ecm_base, meta_df


def train_gru(
    config_path: Optional[str | Path] = None,
    processed_dir: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
    reports_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train PyTorch Hybrid ECM + GRU model and save checkpoint, history, and predictions."""
    cfg = load_config(config_path)
    tr = cfg["training"]
    set_seed(int(tr["random_seed"]))

    root = get_project_root()
    proc_path = Path(processed_dir) if processed_dir is not None else (root / "data" / "processed")
    mod_path = Path(models_dir) if models_dir is not None else (root / "models")
    rep_path = Path(reports_dir) if reports_dir is not None else (root / "reports")
    mod_path.mkdir(parents=True, exist_ok=True)
    rep_path.mkdir(parents=True, exist_ok=True)

    with (proc_path / "scalers.json").open("r", encoding="utf-8") as f:
        scalers = json.load(f)
    norm = scalers["normalization"]
    v_span = float(norm["v_span"])
    t_span = float(norm["temp_span"])

    window_len = get_window_length(cfg)
    stride_train = max(1, int(cfg["logging"].get("window_stride", 2)))

    train_df = pd.read_csv(proc_path / "train.csv")
    val_df = pd.read_csv(proc_path / "val.csv")
    test_df = pd.read_csv(proc_path / "test.csv")

    X_train, y_train, _, _ = build_sliding_windows(train_df, window_len, norm, stride=stride_train)
    X_val, y_val, ecm_val, meta_val = build_sliding_windows(val_df, window_len, norm, stride=1, include_meta=True)
    X_test, y_test, ecm_test, meta_test = build_sliding_windows(test_df, window_len, norm, stride=1, include_meta=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[GRU] device={device} | window={window_len} | "
        f"X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}"
    )

    batch_size = int(tr["batch_size"])
    epochs = int(tr["epochs"])
    lr = float(tr["learning_rate"])
    weight_decay = float(tr.get("weight_decay", 1e-4))
    huber_delta = float(tr.get("huber_delta", 0.02))
    lw = tr.get("loss_weights", {"voltage": 2.0, "soc": 1.5, "temp": 1.5, "soh": 1.5})

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=max(batch_size, 256),
        shuffle=False,
    )

    model = HybridECMGRU(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=int(tr.get("gru_hidden_size", 48)),
        num_layers=int(tr.get("gru_num_layers", 2)),
        dropout=float(tr.get("gru_dropout", 0.1)),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    huber = nn.HuberLoss(delta=huber_delta)
    mse = nn.MSELoss()

    def _compute_loss(pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        l_v = huber(pred[:, 0], target[:, 0])
        l_soc = mse(pred[:, 1], target[:, 1])
        l_t = mse(pred[:, 2], target[:, 2])
        l_soh = mse(pred[:, 3], target[:, 3])
        total = (
            float(lw["voltage"]) * l_v
            + float(lw["soc"]) * l_soc
            + float(lw["temp"]) * l_t
            + float(lw["soh"]) * l_soh
        )
        return total, {
            "total": float(total.item()),
            "voltage": float(l_v.item()),
            "soc": float(l_soc.item()),
            "temp": float(l_t.item()),
            "soh": float(l_soh.item()),
        }

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_acc = {"total": 0.0, "voltage": 0.0, "soc": 0.0, "temp": 0.0, "soh": 0.0}
        tr_n = 0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss, parts = _compute_loss(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            bs = len(bx)
            for k in tr_acc:
                tr_acc[k] += parts[k] * bs
            tr_n += bs

        scheduler.step()

        model.eval()
        va_acc = {"total": 0.0, "voltage": 0.0, "soc": 0.0, "temp": 0.0, "soh": 0.0}
        va_n = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx = bx.to(device)
                by = by.to(device)
                pred = model(bx)
                _, parts = _compute_loss(pred, by)
                bs = len(bx)
                for k in va_acc:
                    va_acc[k] += parts[k] * bs
                va_n += bs

        row = {"epoch": epoch}
        for k in tr_acc:
            row[f"train_{k}"] = tr_acc[k] / max(tr_n, 1)
            row[f"val_{k}"] = va_acc[k] / max(va_n, 1)
        history.append(row)

        if row["val_total"] < best_val_loss:
            best_val_loss = row["val_total"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[GRU] epoch {epoch:2d}/{epochs} | "
                f"train={row['train_total']:.5f} | val={row['val_total']:.5f} "
                f"(v={row['val_voltage']:.5f}, soc={row['val_soc']:.5f}, "
                f"t={row['val_temp']:.5f}, soh={row['val_soh']:.5f})"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ckpt = {
        "state_dict": best_state,
        "input_size": len(FEATURE_COLUMNS),
        "hidden_size": model.hidden_size,
        "num_layers": model.num_layers,
        "dropout": float(tr.get("gru_dropout", 0.1)),
        "window_len": window_len,
        "feature_columns": FEATURE_COLUMNS,
        "normalization": norm,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }
    torch.save(ckpt, mod_path / "gru_model.pt")
    with (rep_path / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"[GRU] Saved best checkpoint (epoch {best_epoch}, val_loss={best_val_loss:.5f})")

    # Predict on val and test sets (batched for low memory)
    def _predict_all(X_np: np.ndarray) -> np.ndarray:
        preds = []
        with torch.no_grad():
            for start in range(0, len(X_np), 512):
                bx = torch.from_numpy(X_np[start : start + 512]).to(device)
                preds.append(model(bx).cpu().numpy())
        return np.concatenate(preds, axis=0)

    preds_by_split: Dict[str, pd.DataFrame] = {}
    for split_name, X_np, ecm_np, meta_df in (
        ("val", X_val, ecm_val, meta_val),
        ("test", X_test, ecm_test, meta_test),
    ):
        raw_out = _predict_all(X_np)
        out = meta_df.copy()
        out["pred_voltage_V"] = ecm_np[:, 0] + raw_out[:, 0] * v_span
        out["pred_soc"] = np.clip(ecm_np[:, 1] + raw_out[:, 1], 0.0, 1.0)
        out["pred_temp_C"] = ecm_np[:, 2] + raw_out[:, 2] * t_span
        out["pred_soh"] = np.clip(raw_out[:, 3], 0.0, 1.0)
        out.to_csv(proc_path / f"gru_{split_name}_preds.csv", index=False)
        preds_by_split[split_name] = out

    return {"model": model, "history": history, "preds": preds_by_split, "checkpoint": ckpt}


if __name__ == "__main__":
    train_gru()
