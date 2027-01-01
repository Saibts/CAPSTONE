"""CSV loader, schema remapper, Coulomb-counting labeler, feature engineer, and run splitter.

Strictly prevents time-series data leakage:
  - Train/val/test splits are strictly by `run_id` (never random rows).
  - Ground-truth `soc` and `soh` use per-run `Q_measured`, while model input features
    use strictly causal observable quantities (`I`, `dt`, `ambient_temp_C`, lagged R0
    step estimator, optional `cycle_count`, and open-loop nominal ECM rollout).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config_loader import (
    CANONICAL_OPTIONAL_COLUMNS,
    CANONICAL_REQUIRED_COLUMNS,
    get_project_root,
    get_reference_resistance_ohm,
    get_temp_span,
    get_voltage_span,
    load_config,
)
from src.ecm_model import ECMParameters, add_ecm_features, fit_ecm_from_runs

# Normalized model input features shared identically across XGBoost, GRU, ONNX, and Twin API.
FEATURE_COLUMNS: List[str] = [
    "i_norm",              # current_A / initial_capacity_ah (C-rate)
    "dt_norm",             # dt_s * sample_rate_hz
    "power_norm",          # (v_nominal * current_A) / (v_nominal * initial_capacity_ah) == C-rate-weighted
    "i_mean_5s_norm",      # causal rolling mean current (C-rate)
    "i_std_5s_norm",       # causal rolling std current (C-rate)
    "di_dt_norm",          # clipped dI/dt in C-rate/s
    "ambient_temp_norm",   # (ambient_temp_C - cfg_ambient) / temp_span
    "aux_load_active",     # 0/1 optional flag
    "enclosure_sealed",    # 0/1 flag
    "cycle_count_norm",    # cycle_count / reference_cycle_life (0 if unavailable)
    "r0_ratio_est",        # lagged causal EWMA R0 / R0_new from load steps (1.0 at start)
    "ecm_soc",             # open-loop nominal ECM SoC [0..1]
    "ecm_v_oc_norm",       # (V_oc_est - v_cutoff) / v_span
    "ecm_v_rc1_norm",      # ecm_v_rc1 / v_span
    "ecm_voltage_norm",    # (ecm_voltage_V - v_cutoff) / v_span
    "ecm_temp_norm",       # (ecm_temp_C - cfg_ambient) / temp_span
    "ecm_ah_norm",         # ecm_ah_discharged / initial_capacity_ah
]

TARGET_COLUMNS: List[str] = ["voltage_V", "soc", "temp_C", "soh"]


def _load_and_remap_csv(csv_path: Path, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Read a raw CSV and map logger columns into the internal canonical schema."""
    raw_df = pd.read_csv(csv_path)
    col_map: Dict[str, str] = cfg["logging"]["column_mapping"]

    # Invert mapping only for columns that actually exist in the CSV
    rename_dict: Dict[str, str] = {}
    for canonical, source in col_map.items():
        if source in raw_df.columns:
            rename_dict[source] = canonical

    df = raw_df.rename(columns=rename_dict).copy()

    # If a real logger CSV omits run_id, derive it from filename
    if "run_id" not in df.columns:
        df["run_id"] = csv_path.stem

    missing = [c for c in CANONICAL_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV '{csv_path.name}' is missing required canonical columns after remapping: {missing}. "
            f"Check 'logging.column_mapping' in config/battery_config.yaml. "
            f"Available columns: {list(raw_df.columns)}"
        )

    # Fill optional columns cleanly if missing (e.g. NASA/CALCE CSVs)
    if "cycle_count" not in df.columns:
        df["cycle_count"] = 0
    if "load_level" not in df.columns:
        df["load_level"] = "unknown"
    if "aux_load_active" not in df.columns:
        df["aux_load_active"] = 0

    keep_cols = list(CANONICAL_REQUIRED_COLUMNS) + list(CANONICAL_OPTIONAL_COLUMNS)
    df = df[keep_cols].copy()

    # Coerce numeric types & drop corrupted rows
    df["run_id"] = df["run_id"].astype(str)
    for num_col in ("timestamp_s", "voltage_V", "current_A", "temp_C", "cycle_count", "aux_load_active"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
    df = df.dropna(subset=["timestamp_s", "voltage_V", "current_A", "temp_C"]).reset_index(drop=True)
    df["cycle_count"] = df["cycle_count"].fillna(0).astype(float)
    df["aux_load_active"] = df["aux_load_active"].fillna(0).astype(int).clip(0, 1)

    # Enforce positive-discharge current convention
    sign = int(cfg["logging"].get("current_discharge_sign", 1))
    df["current_A"] = df["current_A"] * sign
    return df


def _estimate_causal_r0_ratio(
    voltage: np.ndarray,
    current: np.ndarray,
    r0_ref_ohm: float,
    min_step_a: float,
    alpha: float,
) -> np.ndarray:
    """Estimate R0/R0_new causally from load-step voltage jumps, LAGGED by 1 step.

    Because the estimate updated using (voltage[t], current[t]) is only written to
    `out[t+1:]`, `voltage_V[t]` is NEVER used as a feature to predict `voltage_V[t]`.
    """
    n = len(voltage)
    out = np.ones(n, dtype=np.float64)
    ratio = 1.0
    for i in range(n):
        # Record strictly previous estimate BEFORE inspecting step i
        out[i] = ratio
        if i > 0:
            di = float(current[i] - current[i - 1])
            dv = float(voltage[i] - voltage[i - 1])
            if abs(di) >= min_step_a:
                r0_step = -dv / di
                # Sanity filter to ignore sensor glitches or rest recovery reversals
                if 0.2 * r0_ref_ohm <= r0_step <= 6.0 * r0_ref_ohm:
                    ratio_sample = r0_step / max(r0_ref_ohm, 1e-6)
                    ratio = (1.0 - alpha) * ratio + alpha * ratio_sample
    return out


def _infer_enclosure_sealed(run_id: str, default_sealed: bool) -> int:
    """Infer per-run sealed flag without letting default=True overwrite bench runs."""
    rid = run_id.lower()
    if "unsealed" in rid or "open" in rid or "bench" in rid:
        return 0
    if "sealed" in rid:
        return 1
    if any(k in rid for k in ("rest_ocv", "steady_", "dynamic_")):
        return 0
    return 1 if default_sealed else 0


def _resample_run_if_needed(g: pd.DataFrame, target_hz: float) -> pd.DataFrame:
    """Downsample higher-rate logs (e.g., 10 Hz ESP32 CSV) cleanly to target modeling rate."""
    if len(g) < 4 or target_hz <= 0:
        return g
    ts = g["timestamp_s"].to_numpy(dtype=np.float64)
    diffs = np.diff(ts)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return g
    median_dt = float(np.median(diffs))
    target_dt = 1.0 / target_hz
    # Only resample when raw log is significantly faster than target rate (e.g., 10 Hz -> 1 Hz)
    if median_dt >= 0.65 * target_dt:
        return g

    t0 = float(ts[0])
    work = g.copy()
    work["_bin"] = np.floor((ts - t0) / target_dt).astype(np.int64)
    agg: Dict[str, Any] = {
        "run_id": ("run_id", "first"),
        "timestamp_s": ("timestamp_s", "mean"),
        "voltage_V": ("voltage_V", "mean"),
        "current_A": ("current_A", "mean"),
        "temp_C": ("temp_C", "mean"),
        "cycle_count": ("cycle_count", "first"),
        "load_level": ("load_level", "first"),
        "aux_load_active": ("aux_load_active", "max"),
    }
    res = work.groupby("_bin", sort=True, as_index=False).agg(**agg).drop(columns=["_bin"])
    return res.reset_index(drop=True)


def _process_single_run(df_run: pd.DataFrame, cfg: Dict[str, Any], r0_ref_ohm: float) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sort, optionally resample to modeling rate, label ground truth, and engineer features."""
    g = df_run.sort_values("timestamp_s").drop_duplicates(subset=["timestamp_s"]).reset_index(drop=True)
    if len(g) < 5:
        raise ValueError(f"Run '{g['run_id'].iloc[0]}' has fewer than 5 valid rows.")

    b = cfg["battery"]
    th = cfg["thermal"]
    log_cfg = cfg["logging"]

    cap_ah = float(b["initial_capacity_ah"])
    fs = float(log_cfg["sample_rate_hz"])
    g = _resample_run_if_needed(g, target_hz=fs)
    roll_n = max(2, int(round(float(log_cfg.get("rolling_stats_seconds", 5)) * fs)))
    min_step_a = float(log_cfg.get("min_step_current_c_rate", 0.12)) * cap_ah
    alpha = float(log_cfg.get("r0_ewma_alpha", 0.15))

    ts = g["timestamp_s"].to_numpy(dtype=np.float64)
    dt = np.diff(ts, prepend=ts[0])
    dt = np.where(dt < 0.0, 0.0, dt)
    g["dt_s"] = dt

    cur = g["current_A"].to_numpy(dtype=np.float64)
    volt = g["voltage_V"].to_numpy(dtype=np.float64)
    temp = g["temp_C"].to_numpy(dtype=np.float64)

    # Ground-truth Coulomb counting from measured run capacity Q_measured
    dq_ah = np.maximum(cur, 0.0) * dt / 3600.0
    cum_ah = np.cumsum(dq_ah)
    q_measured = float(cum_ah[-1])
    if q_measured <= 1e-6:
        raise ValueError(f"Run '{g['run_id'].iloc[0]}' has zero measured discharge capacity.")

    soc = np.clip(1.0 - cum_ah / q_measured, 0.0, 1.0)
    soh = float(np.clip(q_measured / cap_ah, 0.0, 1.05))
    soh_clamped = float(np.clip(soh, 0.0, 1.0))

    g["Q_measured_ah"] = q_measured
    g["soc"] = soc
    g["soh"] = soh_clamped

    # Ground-truth observable power (EDA/reporting) & causal engineered features
    g["power_W"] = volt * cur
    g["power_nom_W"] = float(b["v_nominal"]) * cur
    i_series = pd.Series(cur)
    g["I_mean_5s"] = i_series.rolling(window=roll_n, min_periods=1).mean().to_numpy(dtype=np.float64)
    g["I_std_5s"] = i_series.rolling(window=roll_n, min_periods=1).std().fillna(0.0).to_numpy(dtype=np.float64)

    di_dt = np.zeros_like(cur)
    valid_dt = dt > 1e-6
    di_dt[1:] = np.where(valid_dt[1:], (cur[1:] - cur[:-1]) / np.where(valid_dt[1:], dt[1:], 1.0), 0.0)
    g["dI_dt"] = di_dt

    # Initial pack temperature approximates ambient temperature for the run
    amb_est = float(np.median(temp[: min(10, len(temp))]))
    g["ambient_temp_C"] = amb_est

    sealed_flag = _infer_enclosure_sealed(str(g["run_id"].iloc[0]), bool(th["enclosure_sealed"]))
    g["enclosure_sealed"] = sealed_flag

    # Strictly lagged causal R0/R0_new estimator from step transitions
    r0_ratio_est = _estimate_causal_r0_ratio(volt, cur, r0_ref_ohm, min_step_a, alpha)
    g["r0_ratio_est"] = r0_ratio_est
    # Run-level measured R0 growth ratio for degradation diagnostics
    run_r0_ratio = float(np.median(r0_ratio_est[len(r0_ratio_est) // 4 :])) if len(r0_ratio_est) >= 4 else float(r0_ratio_est[-1])
    g["r0_ratio_run"] = run_r0_ratio

    summary = {
        "run_id": str(g["run_id"].iloc[0]),
        "n_rows": int(len(g)),
        "duration_s": float(ts[-1] - ts[0]),
        "Q_measured_ah": q_measured,
        "soh": soh_clamped,
        "r0_ratio_run": run_r0_ratio,
        "cycle_count": float(g["cycle_count"].iloc[0]),
        "enclosure_sealed": sealed_flag,
        "load_level": str(g["load_level"].iloc[0]),
        "v_start": float(volt[0]),
        "v_end": float(volt[-1]),
        "t_min": float(temp.min()),
        "t_max": float(temp.max()),
        "ambient_temp_C": amb_est,
    }
    return g, summary


def build_normalization_spec(cfg: Dict[str, Any]) -> Dict[str, float]:
    """Compute hardware-agnostic normalization constants directly from YAML config."""
    return {
        "v_full": float(cfg["battery"]["v_full"]),
        "v_nominal": float(cfg["battery"]["v_nominal"]),
        "v_cutoff": float(cfg["battery"]["v_cutoff"]),
        "v_span": get_voltage_span(cfg),
        "initial_capacity_ah": float(cfg["battery"]["initial_capacity_ah"]),
        "ambient_temp_c": float(cfg["thermal"]["ambient_temp_c"]),
        "max_temp_c": float(cfg["battery"]["max_temp_c"]),
        "temp_span": get_temp_span(cfg),
        "sample_rate_hz": float(cfg["logging"]["sample_rate_hz"]),
        "reference_cycle_life": float(cfg.get("ecm", {}).get("reference_cycle_life", 500)),
    }


def apply_normalized_features(df: pd.DataFrame, norm: Dict[str, float]) -> pd.DataFrame:
    """Attach config-normalized model input columns (FEATURE_COLUMNS)."""
    out = df.copy()
    cap = max(norm["initial_capacity_ah"], 1e-6)
    v_span = max(norm["v_span"], 1e-6)
    t_span = max(norm["temp_span"], 1e-6)
    amb_ref = norm["ambient_temp_c"]
    v_cut = norm["v_cutoff"]
    fs = max(norm["sample_rate_hz"], 1e-6)
    cyc_ref = max(norm["reference_cycle_life"], 1.0)

    out["i_norm"] = out["current_A"] / cap
    out["dt_norm"] = np.clip(out["dt_s"] * fs, 0.0, 10.0)
    out["power_norm"] = (out["power_nom_W"] / (norm["v_nominal"] * cap))
    out["i_mean_5s_norm"] = out["I_mean_5s"] / cap
    out["i_std_5s_norm"] = out["I_std_5s"] / cap
    out["di_dt_norm"] = np.clip(out["dI_dt"] / cap, -5.0, 5.0)
    out["ambient_temp_norm"] = (out["ambient_temp_C"] - amb_ref) / t_span
    out["aux_load_active"] = out["aux_load_active"].astype(float)
    out["enclosure_sealed"] = out["enclosure_sealed"].astype(float)
    out["cycle_count_norm"] = np.clip(out["cycle_count"] / cyc_ref, 0.0, 3.0)
    out["r0_ratio_est"] = np.clip(out["r0_ratio_est"], 0.2, 6.0)
    out["ecm_soc"] = np.clip(out["ecm_soc"], 0.0, 1.0)
    out["ecm_v_oc_norm"] = (out["V_oc_est"] - v_cut) / v_span
    out["ecm_v_rc1_norm"] = out["ecm_v_rc1"] / v_span
    out["ecm_voltage_norm"] = (out["ecm_voltage_V"] - v_cut) / v_span
    out["ecm_temp_norm"] = (out["ecm_temp_C"] - amb_ref) / t_span
    out["ecm_ah_norm"] = np.clip(out["ecm_ah_discharged"] / cap, 0.0, 1.5)
    return out


def split_by_run_id(
    df: pd.DataFrame,
    val_run_ids: List[str],
    test_run_ids: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strictly split dataframe by run_id with zero overlap across splits."""
    val_set = set(val_run_ids)
    test_set = set(test_run_ids)
    all_runs = set(df["run_id"].unique())

    missing_val = val_set - all_runs
    missing_test = test_set - all_runs
    if missing_val or missing_test:
        raise ValueError(
            f"Configured split run_ids not found in dataset. "
            f"missing_val={sorted(missing_val)}, missing_test={sorted(missing_test)}, "
            f"available={sorted(all_runs)}"
        )

    train_set = all_runs - val_set - test_set
    if not train_set:
        raise ValueError("Train split is empty after removing val_run_ids and test_run_ids.")

    assert train_set.isdisjoint(val_set), "Data leakage: train/val run_id overlap!"
    assert train_set.isdisjoint(test_set), "Data leakage: train/test run_id overlap!"
    assert val_set.isdisjoint(test_set), "Data leakage: val/test run_id overlap!"

    train_df = df[df["run_id"].isin(train_set)].copy().reset_index(drop=True)
    val_df = df[df["run_id"].isin(val_set)].copy().reset_index(drop=True)
    test_df = df[df["run_id"].isin(test_set)].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def load_all_raw_runs(raw_dir: Path, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Load and concatenate all CSV files from data/raw/."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. Run `python -m src.generate_synthetic_data` "
            f"or place your real battery logs there."
        )
    parts = [_load_and_remap_csv(p, cfg) for p in csv_files]
    combined = pd.concat(parts, ignore_index=True)
    return combined


def run_data_pipeline(
    config_path: Optional[str | Path] = None,
    raw_dir: Optional[str | Path] = None,
    processed_dir: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Execute end-to-end preprocessing, strict split, ECM fitting, and normalization."""
    cfg = load_config(config_path)
    root = get_project_root()
    raw_path = Path(raw_dir) if raw_dir is not None else (root / "data" / "raw")
    proc_path = Path(processed_dir) if processed_dir is not None else (root / "data" / "processed")
    mod_path = Path(models_dir) if models_dir is not None else (root / "models")
    proc_path.mkdir(parents=True, exist_ok=True)
    mod_path.mkdir(parents=True, exist_ok=True)

    raw_df = load_all_raw_runs(raw_path, cfg)
    r0_ref = get_reference_resistance_ohm(cfg, "r0")

    processed_runs: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    for rid, g in raw_df.groupby("run_id", sort=True):
        proc_g, summ = _process_single_run(g, cfg, r0_ref_ohm=r0_ref)
        processed_runs.append(proc_g)
        summaries.append(summ)

    full_df = pd.concat(processed_runs, ignore_index=True)
    summary_df = pd.DataFrame(summaries).sort_values("run_id").reset_index(drop=True)
    summary_df.to_csv(proc_path / "run_summary.csv", index=False)

    val_ids = list(cfg["training"]["val_run_ids"])
    test_ids = list(cfg["training"]["test_run_ids"])
    train_df, val_df, test_df = split_by_run_id(full_df, val_ids, test_ids)

    # Fit ECM strictly on TRAIN runs ONLY (zero leakage from val/test)
    ecm_params = fit_ecm_from_runs(train_df, cfg)
    ecm_params.save(mod_path / "ecm_params.json")

    # Add causal open-loop ECM rollout features using fitted TRAIN ECM parameters
    # Recompute lagged r0_ratio_est using the fitted r0_new_ohm for consistent scaling
    norm = build_normalization_spec(cfg)
    norm["r0_new_ohm"] = ecm_params.r0_new_ohm
    min_step_a = float(cfg["logging"].get("min_step_current_c_rate", 0.12)) * float(cfg["battery"]["initial_capacity_ah"])
    alpha = float(cfg["logging"].get("r0_ewma_alpha", 0.15))

    splits: Dict[str, pd.DataFrame] = {"train": train_df, "val": val_df, "test": test_df}
    for name, sdf in splits.items():
        # Update r0_ratio_est relative to fitted r0_new_ohm
        updated_parts = []
        for _, rg in sdf.groupby("run_id", sort=False):
            rg = rg.sort_values("timestamp_s").copy()
            rg["r0_ratio_est"] = _estimate_causal_r0_ratio(
                rg["voltage_V"].to_numpy(dtype=np.float64),
                rg["current_A"].to_numpy(dtype=np.float64),
                ecm_params.r0_new_ohm,
                min_step_a,
                alpha,
            )
            updated_parts.append(rg)
        sdf = pd.concat(updated_parts, ignore_index=True)
        sdf = add_ecm_features(sdf, ecm_params, cfg)
        sdf = apply_normalized_features(sdf, norm)
        sdf.to_csv(proc_path / f"{name}.csv", index=False)
        splits[name] = sdf

    scaler_payload = {
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "normalization": norm,
        "train_run_ids": sorted(splits["train"]["run_id"].unique().tolist()),
        "val_run_ids": sorted(splits["val"]["run_id"].unique().tolist()),
        "test_run_ids": sorted(splits["test"]["run_id"].unique().tolist()),
    }
    with (proc_path / "scalers.json").open("w", encoding="utf-8") as f:
        json.dump(scaler_payload, f, indent=2)

    print(
        f"[PIPELINE] Processed {len(summary_df)} runs -> "
        f"train={len(scaler_payload['train_run_ids'])} runs ({len(splits['train'])} rows), "
        f"val={len(scaler_payload['val_run_ids'])} runs ({len(splits['val'])} rows), "
        f"test={len(scaler_payload['test_run_ids'])} runs ({len(splits['test'])} rows)"
    )
    print(
        f"[ECM] Fit on TRAIN only -> V_RMSE={ecm_params.fit_voltage_rmse_v:.4f} V, "
        f"T_RMSE={ecm_params.fit_temp_rmse_c:.3f} C, R0={ecm_params.r0_new_ohm:.4f} ohm, "
        f"R1={ecm_params.r1_new_ohm:.4f} ohm, C1={ecm_params.c1_f:.1f} F"
    )
    return {
        "splits": splits,
        "summary": summary_df,
        "ecm_params": ecm_params,
        "scalers": scaler_payload,
    }


if __name__ == "__main__":
    run_data_pipeline()
