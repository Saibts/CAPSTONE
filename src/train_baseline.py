"""Tier 1 Baseline Model: 1RC ECM + XGBoost residual predictors.

Predicts residuals on top of the open-loop nominal ECM rollout for:
  - voltage_V = ecm_voltage_V + XGB_residual_v
  - soc       = clip(ecm_soc + XGB_residual_soc, 0, 1)
  - temp_C    = ecm_temp_C + XGB_residual_temp
  - soh       = clip(XGB_soh, 0, 1)
Uses Huber/pseudo-Huber objective for voltage (robust to load spikes) and MSE for others.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config_loader import get_project_root, load_config
from src.data_pipeline import FEATURE_COLUMNS


def _make_xgb_regressor(
    objective: str,
    seed: int,
    n_estimators: int = 350,
    max_depth: int = 5,
    learning_rate: float = 0.05,
) -> xgb.XGBRegressor:
    kwargs: Dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.05,
        "reg_lambda": 1.0,
        "objective": objective,
        "random_state": seed,
        "n_jobs": -1,
        "early_stopping_rounds": 30,
        "tree_method": "hist",
    }
    if objective == "reg:pseudohubererror":
        kwargs["huber_slope"] = 0.02
    return xgb.XGBRegressor(**kwargs)


def train_baseline(
    config_path: Optional[str | Path] = None,
    processed_dir: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train Tier 1 ECM + XGBoost residual models and save predictions + artifacts."""
    cfg = load_config(config_path)
    root = get_project_root()
    proc_path = Path(processed_dir) if processed_dir is not None else (root / "data" / "processed")
    mod_path = Path(models_dir) if models_dir is not None else (root / "models")
    mod_path.mkdir(parents=True, exist_ok=True)

    with (proc_path / "scalers.json").open("r", encoding="utf-8") as f:
        scalers = json.load(f)
    norm = scalers["normalization"]
    v_span = float(norm["v_span"])
    t_span = float(norm["temp_span"])
    seed = int(cfg["training"]["random_seed"])

    train_df = pd.read_csv(proc_path / "train.csv")
    val_df = pd.read_csv(proc_path / "val.csv")
    test_df = pd.read_csv(proc_path / "test.csv")

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    X_val = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    # Normalized residual targets
    targets_train = {
        "voltage_res": (train_df["voltage_V"] - train_df["ecm_voltage_V"]).to_numpy(dtype=np.float32) / v_span,
        "soc_res": (train_df["soc"] - train_df["ecm_soc"]).to_numpy(dtype=np.float32),
        "temp_res": (train_df["temp_C"] - train_df["ecm_temp_C"]).to_numpy(dtype=np.float32) / t_span,
        "soh": train_df["soh"].to_numpy(dtype=np.float32),
    }
    targets_val = {
        "voltage_res": (val_df["voltage_V"] - val_df["ecm_voltage_V"]).to_numpy(dtype=np.float32) / v_span,
        "soc_res": (val_df["soc"] - val_df["ecm_soc"]).to_numpy(dtype=np.float32),
        "temp_res": (val_df["temp_C"] - val_df["ecm_temp_C"]).to_numpy(dtype=np.float32) / t_span,
        "soh": val_df["soh"].to_numpy(dtype=np.float32),
    }

    objectives = {
        "voltage_res": "reg:pseudohubererror",
        "soc_res": "reg:squarederror",
        "temp_res": "reg:squarederror",
        "soh": "reg:squarederror",
    }

    models: Dict[str, xgb.XGBRegressor] = {}
    for name, obj in objectives.items():
        model = _make_xgb_regressor(
            objective=obj,
            seed=seed,
            n_estimators=400 if name != "soh" else 200,
            max_depth=5 if name != "soh" else 4,
            learning_rate=0.05,
        )
        model.fit(
            X_train,
            targets_train[name],
            eval_set=[(X_val, targets_val[name])],
            verbose=False,
        )
        models[name] = model
        print(f"[XGB] Trained '{name}' ({obj}) -> best_iter={model.best_iteration}")

    # Save pickled baseline bundle
    bundle = {
        "feature_columns": FEATURE_COLUMNS,
        "normalization": norm,
        "models": models,
    }
    with (mod_path / "baseline_xgb.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    # Generate and save test & val predictions for evaluation
    preds_by_split: Dict[str, pd.DataFrame] = {}
    for split_name, sdf, X_mat in (("val", val_df, X_val), ("test", test_df, X_test)):
        v_pred = sdf["ecm_voltage_V"].to_numpy() + models["voltage_res"].predict(X_mat) * v_span
        soc_pred = np.clip(sdf["ecm_soc"].to_numpy() + models["soc_res"].predict(X_mat), 0.0, 1.0)
        t_pred = sdf["ecm_temp_C"].to_numpy() + models["temp_res"].predict(X_mat) * t_span
        soh_pred = np.clip(models["soh"].predict(X_mat), 0.0, 1.0)

        out = sdf[["run_id", "timestamp_s", "voltage_V", "current_A", "soc", "temp_C", "soh", "cycle_count", "r0_ratio_run"]].copy()
        out["pred_voltage_V"] = v_pred
        out["pred_soc"] = soc_pred
        out["pred_temp_C"] = t_pred
        out["pred_soh"] = soh_pred
        out.to_csv(proc_path / f"baseline_{split_name}_preds.csv", index=False)
        preds_by_split[split_name] = out

    return {"models": models, "preds": preds_by_split}


if __name__ == "__main__":
    train_baseline()
