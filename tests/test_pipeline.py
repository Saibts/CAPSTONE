"""Unit and integration tests for the AUV Battery Digital Twin repository."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import torch

from src.config_loader import (
    ConfigValidationError,
    get_project_root,
    load_config,
    validate_config,
)
from src.data_pipeline import (
    FEATURE_COLUMNS,
    _infer_enclosure_sealed,
    _load_and_remap_csv,
    _resample_run_if_needed,
    split_by_run_id,
)
from src.train_gru import HybridECMGRU
from src.twin_interface import BatteryDigitalTwin

ROOT = get_project_root()


def test_config_loads_and_validates() -> None:
    cfg = load_config()
    for section in ("battery", "thermal", "logging", "training", "targets"):
        assert section in cfg


def test_config_rejects_invalid_voltage_order() -> None:
    cfg = copy.deepcopy(load_config())
    cfg["battery"]["v_cutoff"] = cfg["battery"]["v_full"] + 1.0
    with pytest.raises(ConfigValidationError):
        validate_config(cfg)


def test_config_rejects_overlapping_val_test_runs() -> None:
    cfg = copy.deepcopy(load_config())
    cfg["training"]["val_run_ids"] = [cfg["training"]["test_run_ids"][0]]
    with pytest.raises(ConfigValidationError):
        validate_config(cfg)


def test_column_remapping_optional_columns(tmp_path: Path) -> None:
    cfg = copy.deepcopy(load_config())
    cfg["logging"]["column_mapping"] = {
        "run_id": "mission",
        "timestamp_s": "t",
        "voltage_V": "v_pack",
        "current_A": "i_pack",
        "temp_C": "temp_pack",
    }
    cfg["logging"]["current_discharge_sign"] = -1
    csv_file = tmp_path / "custom_logger.csv"
    pd.DataFrame(
        {
            "mission": ["r1"] * 5,
            "t": [0, 1, 2, 3, 4],
            "v_pack": [12.5, 12.4, 12.3, 12.2, 12.1],
            "i_pack": [-2.0, -2.0, -2.5, -2.5, -2.0],
            "temp_pack": [22.0, 22.1, 22.2, 22.3, 22.4],
        }
    ).to_csv(csv_file, index=False)

    df = _load_and_remap_csv(csv_file, cfg)
    assert (df["current_A"] > 0).all()
    assert "cycle_count" in df.columns
    assert "aux_load_active" in df.columns
    assert "load_level" in df.columns


def test_zero_data_leakage_across_splits() -> None:
    proc = ROOT / "data" / "processed"
    train_df = pd.read_csv(proc / "train.csv")
    val_df = pd.read_csv(proc / "val.csv")
    test_df = pd.read_csv(proc / "test.csv")

    train_runs = set(train_df["run_id"].unique())
    val_runs = set(val_df["run_id"].unique())
    test_runs = set(test_df["run_id"].unique())

    assert train_runs.isdisjoint(val_runs), "Train/Val run leakage detected!"
    assert train_runs.isdisjoint(test_runs), "Train/Test run leakage detected!"
    assert val_runs.isdisjoint(test_runs), "Val/Test run leakage detected!"

    # Confirm held-out test split includes unseen aged (< 90% SoH) discharge runs
    test_soh_min = test_df.groupby("run_id")["soh"].first().min()
    assert test_soh_min < 0.90, "Test split needs aged (<90% SoH) runs."
    assert len(train_runs) > 0 and len(val_runs) > 0 and len(test_runs) > 0


def test_split_helper_rejects_missing_run_id() -> None:
    df = pd.DataFrame({"run_id": ["a", "b", "c"], "x": [1, 2, 3]})
    with pytest.raises(ValueError):
        split_by_run_id(df, val_run_ids=["nonexistent"], test_run_ids=["c"])


def test_physics_bounds_all_five_parameters() -> None:
    cfg = load_config()
    v_cut = float(cfg["battery"]["v_cutoff"])
    v_full = float(cfg["battery"]["v_full"])
    amb = float(cfg["thermal"]["ambient_temp_c"])

    proc = ROOT / "data" / "processed"
    for split in ("train", "val", "test"):
        df = pd.read_csv(proc / f"{split}.csv")
        assert np.isfinite(df[FEATURE_COLUMNS].to_numpy()).all(), f"Non-finite features in {split}"
        # Real datasets (e.g. NASA B0007) can dip below nominal cell cutoff under load sag
        assert df["voltage_V"].min() >= v_cut - 0.8
        assert df["voltage_V"].max() <= v_full + 0.5
        assert df["current_A"].min() >= 0.0
        assert (df["soc"] >= 0.0).all() and (df["soc"] <= 1.0).all()
        assert df["temp_C"].min() >= amb - 10.0
        assert df["temp_C"].max() <= 100.0
        assert (df["soh"] > 0.0).all() and (df["soh"] <= 1.05).all()


def test_onnx_vs_pytorch_parity() -> None:
    mod_dir = ROOT / "models"
    ckpt = torch.load(mod_dir / "gru_model.pt", map_location="cpu", weights_only=False)
    model = HybridECMGRU(
        input_size=int(ckpt["input_size"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.5, size=(12, int(ckpt["window_len"]), int(ckpt["input_size"]))).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(x)).numpy()

    sess = ort.InferenceSession(str(mod_dir / "battery_twin.onnx"), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"features_window": x})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    assert max_diff <= 1e-4, f"ONNX parity error {max_diff:.3e} exceeded 1e-4"


def test_closed_loop_twin_inference() -> None:
    cfg = load_config()
    cap = float(cfg["battery"]["initial_capacity_ah"])
    amb = float(cfg["thermal"]["ambient_temp_c"])

    twin = BatteryDigitalTwin(model_dir=ROOT / "models", initial_soc=1.0, initial_soh=1.0, cycle_count=0)
    expected_keys = {
        "voltage_V",
        "current_A",
        "soc",
        "temp_C",
        "soh",
        "remaining_time_s",
        "cutoff_warning",
        "health_warning",
    }

    dt_step = 1.0 / float(cfg["logging"]["sample_rate_hz"])
    socs = []
    temps = []
    volts = []
    for step_idx in range(100):
        cur_a = 0.8 * cap if step_idx % 20 < 15 else 0.1 * cap
        # Simulate a voltage drop feedback in closed-loop mode
        est_v = float(cfg["battery"]["v_nominal"]) - 0.15 * cur_a
        out = twin.step(current_A=cur_a, dt_s=dt_step, ambient_temp_C=amb, measured_voltage_V=est_v)
        assert expected_keys.issubset(out.keys())
        assert np.isfinite(out["voltage_V"])
        assert 0.0 <= out["soc"] <= 1.0
        assert 0.0 <= out["soh"] <= 1.0
        assert out["remaining_time_s"] >= 0.0
        assert isinstance(out["cutoff_warning"], bool)
        assert isinstance(out["health_warning"], bool)
        socs.append(out["soc"])
        temps.append(out["temp_C"])
        volts.append(out["voltage_V"])

    # Sanity check physical trends over 200 s discharge
    assert socs[-1] < socs[0], "SoC should decrease during discharge"
    assert temps[-1] >= temps[0] - 0.5, "Temperature should not collapse during discharge"


def test_reports_and_artifacts_exist() -> None:
    reports = ROOT / "reports"
    models = ROOT / "models"
    for fname in (
        "ocv_soc_curve.png",
        "heldout_dynamic_predictions.png",
        "soh_degradation_curve.png",
        "error_distribution.png",
        "training_curves.png",
        "metrics_summary.json",
    ):
        assert (reports / fname).exists(), f"Missing report artifact: {fname}"
    for fname in ("battery_twin.onnx", "twin_config.json", "ecm_params.json", "baseline_xgb.pkl", "gru_model.pt"):
        assert (models / fname).exists(), f"Missing model artifact: {fname}"

    with (reports / "metrics_summary.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    assert "hybrid_gru" in metrics and "baseline_xgb" in metrics


def test_esp32_10hz_remap_and_resample(tmp_path: Path) -> None:
    cfg = load_config()
    t = np.arange(0, 10.0, 0.1)  # 10 Hz for 10 s -> 100 rows
    csv_file = tmp_path / "pool_test_01.csv"
    pd.DataFrame(
        {
            "timestamp_s": t,
            "voltage_V": np.linspace(4.15, 3.85, len(t)),
            "current_A": np.full(len(t), 1.8),
            "temp_C": np.linspace(25.0, 25.4, len(t)),
            "pump_pwm": np.full(len(t), 180),
            "servo_active": (np.arange(len(t)) % 10 == 0).astype(int),
        }
    ).to_csv(csv_file, index=False)

    df = _load_and_remap_csv(csv_file, cfg)
    assert "load_level" in df.columns and "aux_load_active" in df.columns
    down = _resample_run_if_needed(df, target_hz=1.0)
    assert 9 <= len(down) <= 11
    assert _infer_enclosure_sealed("run_steady_med_100", True) == 0
    assert _infer_enclosure_sealed("run_sealed_100_tr", False) == 1
    assert _infer_enclosure_sealed("pool_test_01", True) == 1
