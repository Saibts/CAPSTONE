"""Evaluation metrics, config-driven pass/fail checks, and diagnostic plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_loader import get_project_root, load_config
from src.ecm_model import ECMParameters, eval_ocv, generic_ocv_curve


def compute_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """Compute regression metrics for all predicted battery parameters."""
    v_err = df["pred_voltage_V"].to_numpy() - df["voltage_V"].to_numpy()
    soc_err = df["pred_soc"].to_numpy() - df["soc"].to_numpy()
    t_err = df["pred_temp_C"].to_numpy() - df["temp_C"].to_numpy()
    soh_err = df["pred_soh"].to_numpy() - df["soh"].to_numpy()

    return {
        "voltage_rmse_v": float(np.sqrt(np.mean(v_err ** 2))),
        "voltage_mae_v": float(np.mean(np.abs(v_err))),
        "voltage_max_abs_v": float(np.max(np.abs(v_err))),
        "soc_rmse": float(np.sqrt(np.mean(soc_err ** 2))),
        "soc_mae": float(np.mean(np.abs(soc_err))),
        "temp_rmse_c": float(np.sqrt(np.mean(t_err ** 2))),
        "temp_mae_c": float(np.mean(np.abs(t_err))),
        "soh_rmse": float(np.sqrt(np.mean(soh_err ** 2))),
        "soh_mae": float(np.mean(np.abs(soh_err))),
        "current_mean_a": float(df["current_A"].mean()),
        "current_max_a": float(df["current_A"].max()),
        "n_rows": int(len(df)),
    }


def check_targets(metrics: Dict[str, float], targets: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Evaluate pass/fail against config/battery_config.yaml targets."""
    checks = {
        "voltage_rmse_v": ("max_voltage_rmse_v", metrics["voltage_rmse_v"], float(targets["max_voltage_rmse_v"])),
        "soc_mae": ("max_soc_mae", metrics["soc_mae"], float(targets["max_soc_mae"])),
        "temp_rmse_c": ("max_temp_rmse_c", metrics["temp_rmse_c"], float(targets["max_temp_rmse_c"])),
        "soh_mae": ("max_soh_mae", metrics["soh_mae"], float(targets["max_soh_mae"])),
    }
    result: Dict[str, Dict[str, Any]] = {}
    for metric_name, (cfg_key, value, limit) in checks.items():
        result[metric_name] = {
            "target_key": cfg_key,
            "value": value,
            "limit": limit,
            "passed": bool(value <= limit),
        }
    return result


def _plot_ocv_soc(
    train_df: pd.DataFrame,
    ecm_params: ECMParameters,
    out_path: Path,
) -> None:
    soc_grid = np.linspace(0.0, 1.0, 200)
    ocv_fit = eval_ocv(ecm_params, soc_grid)
    ocv_prior = generic_ocv_curve(soc_grid, ecm_params.v_cutoff, ecm_params.v_full)

    low_c_thresh = 0.08 * ecm_params.initial_capacity_ah
    rest_df = train_df[train_df["current_A"].abs() <= low_c_thresh]

    fig, ax = plt.subplots(figsize=(8, 5))
    if len(rest_df) > 0:
        sample = rest_df.sample(n=min(1500, len(rest_df)), random_state=42)
        ax.scatter(sample["soc"] * 100.0, sample["voltage_V"], s=8, alpha=0.35, color="tab:gray", label="Rest/low-current samples")
    ax.plot(soc_grid * 100.0, ocv_prior, "--", color="tab:orange", linewidth=1.6, label="Generic prior OCV(SoC)")
    ax.plot(soc_grid * 100.0, ocv_fit, "-", color="tab:blue", linewidth=2.2, label="Fitted 1RC ECM OCV(SoC)")
    ax.axhline(ecm_params.v_cutoff, color="tab:red", linestyle=":", linewidth=1.2, label=f"Cutoff ({ecm_params.v_cutoff:.2f} V)")
    ax.set_xlabel("State of Charge [%]")
    ax.set_ylabel("Open-Circuit Voltage [V]")
    ax.set_title("OCV–SoC Curve (Train Rest Samples vs Fitted ECM)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_heldout_dynamic(
    base_test: pd.DataFrame,
    gru_test: pd.DataFrame,
    out_path: Path,
) -> None:
    # Prefer a dynamic_mission run if present, otherwise a mid-life held-out run
    run_ids = sorted(gru_test["run_id"].unique().tolist())
    chosen = next((r for r in run_ids if "dynamic" in r.lower()), run_ids[len(run_ids) // 2])

    b_run = base_test[base_test["run_id"] == chosen].sort_values("timestamp_s")
    g_run = gru_test[gru_test["run_id"] == chosen].sort_values("timestamp_s")
    t_min = g_run["timestamp_s"].to_numpy() / 60.0

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    # 1. Voltage
    axes[0].plot(t_min, g_run["voltage_V"], color="black", linewidth=1.6, label="Actual")
    axes[0].plot(t_min, b_run["pred_voltage_V"], color="tab:orange", linestyle="--", linewidth=1.2, alpha=0.9, label="ECM+XGBoost")
    axes[0].plot(t_min, g_run["pred_voltage_V"], color="tab:blue", linewidth=1.2, alpha=0.9, label="Hybrid ECM+GRU")
    axes[0].set_ylabel("Voltage [V]")
    axes[0].set_title(f"Held-Out Run Predictions: {chosen} (True SoH = {g_run['soh'].iloc[0]*100:.1f}%)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # 2. SoC
    axes[1].plot(t_min, g_run["soc"] * 100.0, color="black", linewidth=1.6, label="Actual")
    axes[1].plot(t_min, b_run["pred_soc"] * 100.0, color="tab:orange", linestyle="--", linewidth=1.2, label="ECM+XGBoost")
    axes[1].plot(t_min, g_run["pred_soc"] * 100.0, color="tab:blue", linewidth=1.2, label="Hybrid ECM+GRU")
    axes[1].set_ylabel("SoC [%]")
    axes[1].legend(loc="upper right", ncol=3, fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # 3. Temperature
    axes[2].plot(t_min, g_run["temp_C"], color="black", linewidth=1.6, label="Actual")
    axes[2].plot(t_min, b_run["pred_temp_C"], color="tab:orange", linestyle="--", linewidth=1.2, label="ECM+XGBoost")
    axes[2].plot(t_min, g_run["pred_temp_C"], color="tab:blue", linewidth=1.2, label="Hybrid ECM+GRU")
    axes[2].set_ylabel("Temp [°C]")
    axes[2].legend(loc="upper left", ncol=3, fontsize=9)
    axes[2].grid(True, alpha=0.3)

    # 4. Current (context for all 5 battery parameters)
    axes[3].plot(t_min, g_run["current_A"], color="tab:purple", linewidth=1.0, label="Load Current [A]")
    axes[3].set_ylabel("Current [A]")
    axes[3].set_xlabel("Time [min]")
    axes[3].legend(loc="upper right", fontsize=9)
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_soh_degradation(
    base_val: pd.DataFrame,
    base_test: pd.DataFrame,
    gru_val: pd.DataFrame,
    gru_test: pd.DataFrame,
    run_summary: pd.DataFrame,
    soh_warn_threshold: float,
    out_path: Path,
) -> None:
    def _agg_runs(df: pd.DataFrame, split_label: str) -> pd.DataFrame:
        grp = (
            df.groupby("run_id", as_index=False)
            .agg(
                cycle_count=("cycle_count", "first"),
                soh_true=("soh", "first"),
                soh_pred=("pred_soh", "mean"),
                r0_ratio=("r0_ratio_run", "first"),
            )
        )
        grp["split"] = split_label
        return grp

    b_all = pd.concat([_agg_runs(base_val, "val"), _agg_runs(base_test, "test")], ignore_index=True)
    g_all = pd.concat([_agg_runs(gru_val, "val"), _agg_runs(gru_test, "test")], ignore_index=True)
    all_runs = run_summary.sort_values("cycle_count")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: SoH vs Cycle Count
    ax1.scatter(all_runs["cycle_count"], all_runs["soh"] * 100.0, s=16, color="tab:gray", alpha=0.35, label="All runs actual SoH")
    ax1.scatter(b_all["cycle_count"], b_all["soh_pred"] * 100.0,
                marker="s", s=26, alpha=0.75, color="tab:orange", zorder=4, label="ECM+XGBoost (val/test)")
    ax1.scatter(g_all["cycle_count"], g_all["soh_pred"] * 100.0,
                marker="^", s=30, alpha=0.85, color="tab:blue", zorder=5, label="Hybrid ECM+GRU (val/test)")
    ax1.scatter(g_all["cycle_count"], g_all["soh_true"] * 100.0,
                marker="o", s=14, color="black", zorder=6, label="Actual (val/test)")
    ax1.axhline(soh_warn_threshold * 100.0, color="tab:red", linestyle="--", linewidth=1.2,
                label=f"Warning threshold ({soh_warn_threshold*100:.0f}%)")
    ax1.set_xlabel("Cycle Count")
    ax1.set_ylabel("State of Health (SoH) [%]")
    ax1.set_title("SoH Degradation: Predicted vs Actual")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    # Right: Internal resistance growth R0/R0_new vs SoH
    ax2.scatter(all_runs["soh"] * 100.0, all_runs["r0_ratio_run"], c=all_runs["cycle_count"],
                cmap="viridis", s=65, edgecolor="black", linewidth=0.5)
    ax2.axvline(soh_warn_threshold * 100.0, color="tab:red", linestyle="--", linewidth=1.2)
    ax2.invert_xaxis()
    ax2.set_xlabel("Actual SoH [%] (aging ->)")
    ax2.set_ylabel("Estimated R0 / R0_new")
    ax2.set_title("Internal Resistance Growth Tracked from Steps")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_error_distribution(
    base_test: pd.DataFrame,
    gru_test: pd.DataFrame,
    out_path: Path,
) -> None:
    specs = [
        ("Voltage Error [V]", "pred_voltage_V", "voltage_V", 1.0),
        ("SoC Error [%]", "pred_soc", "soc", 100.0),
        ("Temperature Error [°C]", "pred_temp_C", "temp_C", 1.0),
        ("SoH Error [%]", "pred_soh", "soh", 100.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (label, pcol, tcol, scale) in zip(axes.flat, specs):
        b_err = (base_test[pcol].to_numpy() - base_test[tcol].to_numpy()) * scale
        g_err = (gru_test[pcol].to_numpy() - gru_test[tcol].to_numpy()) * scale
        ax.hist(b_err, bins=40, alpha=0.45, color="tab:orange", density=True, label="ECM+XGBoost")
        ax.hist(g_err, bins=40, alpha=0.55, color="tab:blue", density=True, label="Hybrid ECM+GRU")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.set_title(f"Test Set {label} Distribution")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_training_curves(history_path: Path, out_path: Path) -> None:
    if not history_path.exists():
        return
    with history_path.open("r", encoding="utf-8") as f:
        hist = json.load(f)
    df = pd.DataFrame(hist)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(df["epoch"], df["train_total"], label="Train total loss", linewidth=2.0)
    axes[0].plot(df["epoch"], df["val_total"], label="Val total loss", linewidth=2.0)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Loss")
    axes[0].set_title("Hybrid ECM+GRU Total Loss")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    for comp, color in (("voltage", "tab:blue"), ("soc", "tab:green"), ("temp", "tab:red"), ("soh", "tab:purple")):
        axes[1].plot(df["epoch"], df[f"val_{comp}"], label=f"Val {comp}", color=color, linewidth=1.7)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Component Loss (Normalized)")
    axes[1].set_title("Validation Loss by Parameter")
    axes[1].set_yscale("log")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_all(
    config_path: Optional[str | Path] = None,
    processed_dir: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
    reports_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate baseline & GRU models on val/test sets and generate all 5 plots."""
    cfg = load_config(config_path)
    root = get_project_root()
    proc_path = Path(processed_dir) if processed_dir is not None else (root / "data" / "processed")
    mod_path = Path(models_dir) if models_dir is not None else (root / "models")
    rep_path = Path(reports_dir) if reports_dir is not None else (root / "reports")
    rep_path.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(proc_path / "train.csv")
    run_summary = pd.read_csv(proc_path / "run_summary.csv")
    ecm_params = ECMParameters.load(mod_path / "ecm_params.json")

    base_val = pd.read_csv(proc_path / "baseline_val_preds.csv")
    base_test = pd.read_csv(proc_path / "baseline_test_preds.csv")
    gru_val = pd.read_csv(proc_path / "gru_val_preds.csv")
    gru_test = pd.read_csv(proc_path / "gru_test_preds.csv")

    targets = cfg["targets"]
    results = {
        "battery_name": cfg["battery"]["name"],
        "targets": targets,
        "baseline_xgb": {
            "val": compute_metrics(base_val),
            "test": compute_metrics(base_test),
        },
        "hybrid_gru": {
            "val": compute_metrics(gru_val),
            "test": compute_metrics(gru_test),
        },
    }
    results["baseline_xgb"]["test_checks"] = check_targets(results["baseline_xgb"]["test"], targets)
    results["hybrid_gru"]["test_checks"] = check_targets(results["hybrid_gru"]["test"], targets)

    # Per-run test breakdown
    per_run: Dict[str, Any] = {}
    for rid in sorted(gru_test["run_id"].unique().tolist()):
        per_run[rid] = {
            "baseline_xgb": compute_metrics(base_test[base_test["run_id"] == rid]),
            "hybrid_gru": compute_metrics(gru_test[gru_test["run_id"] == rid]),
        }
    results["per_test_run"] = per_run

    with (rep_path / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Generate all 5 required diagnostic plots
    _plot_ocv_soc(train_df, ecm_params, rep_path / "ocv_soc_curve.png")
    _plot_heldout_dynamic(base_test, gru_test, rep_path / "heldout_dynamic_predictions.png")
    _plot_soh_degradation(
        base_val,
        base_test,
        gru_val,
        gru_test,
        run_summary,
        float(cfg["battery"]["soh_warning_threshold"]),
        rep_path / "soh_degradation_curve.png",
    )
    _plot_error_distribution(base_test, gru_test, rep_path / "error_distribution.png")
    _plot_training_curves(rep_path / "training_history.json", rep_path / "training_curves.png")

    # Pretty console report
    print("\n================ HELD-OUT TEST EVALUATION ================")
    for model_key, label in (("baseline_xgb", "Tier 1: ECM + XGBoost"), ("hybrid_gru", "Tier 2: Hybrid ECM + GRU")):
        m = results[model_key]["test"]
        checks = results[model_key]["test_checks"]
        print(f"\n[{label}]")
        for metric_name, info in checks.items():
            status = "PASS" if info["passed"] else "FAIL"
            print(f"  {metric_name:18s}: {info['value']:.5f}  (target <= {info['limit']:.5f})  [{status}]")
        print(
            f"  Extra stats       : V_MAE={m['voltage_mae_v']:.5f} V, "
            f"T_MAE={m['temp_mae_c']:.4f} C, SoC_RMSE={m['soc_rmse']:.5f}, "
            f"SoH_RMSE={m['soh_rmse']:.5f}, I_mean={m['current_mean_a']:.3f} A"
        )
    print("\n[EVAL] Saved 5 diagnostic plots and metrics_summary.json to reports/")
    return results


if __name__ == "__main__":
    evaluate_all()
