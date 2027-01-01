"""Single-command end-to-end runner for the AUV Battery Digital Twin pipeline.

Uses REAL public battery datasets (NASA PCoE Li-ion Battery Aging Dataset) by default,
or any user-supplied CSV logs dropped into data/raw/ matching config/battery_config.yaml.
Synthetic data generation is NOT used during training.

Steps:
  1. Download & convert real NASA PCoE dataset if data/raw/ is empty (or --download-real)
  2. Run config-driven data pipeline (remap, Coulomb-count, features, strict split, ECM fit)
  3. Train Tier 1 baseline (1RC ECM + XGBoost residual model)
  4. Train Tier 2 sequence model (PyTorch Hybrid ECM + GRU)
  5. Evaluate both models, check config thresholds, save diagnostic plots
  6. Export Hybrid ECM + GRU to ONNX + twin_config.json and verify parity
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from src.config_loader import get_project_root, load_config
from src.data_pipeline import run_data_pipeline
from src.download_real_data import download_and_convert_real_data
from src.evaluate import evaluate_all
from src.export_onnx import export_to_onnx
from src.train_baseline import train_baseline
from src.train_gru import train_gru


def run_all(
    config_path: Optional[str | Path] = None,
    download_real: bool = False,
    source: str = "nasa",
    cycle_stride: int = 3,
) -> None:
    _ = load_config(config_path)
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    existing_csvs = sorted(raw_dir.glob("*.csv"))
    if download_real or not existing_csvs:
        print(f"=== Step 1/6: Downloading real public battery dataset ({source}) ===")
        download_and_convert_real_data(
            source=source,
            cycle_stride=cycle_stride,
            clear_raw_first=True,
            raw_dir=raw_dir,
        )
    else:
        print(f"=== Step 1/6: Using {len(existing_csvs)} existing real CSV file(s) in data/raw/ ===")

    print("\n=== Step 2/6: Running preprocessing, feature engineering & ECM fit ===")
    run_data_pipeline(config_path=config_path)

    print("\n=== Step 3/6: Training Tier 1 Baseline (1RC ECM + XGBoost) ===")
    train_baseline(config_path=config_path)

    print("\n=== Step 4/6: Training Tier 2 Model (PyTorch Hybrid ECM + GRU) ===")
    train_gru(config_path=config_path)

    print("\n=== Step 5/6: Evaluating models & generating diagnostic plots ===")
    evaluate_all(config_path=config_path)

    print("\n=== Step 6/6: Exporting ONNX model & verifying PyTorch parity ===")
    export_to_onnx(config_path=config_path)

    print("\n[DONE] Full real-data Battery Digital Twin pipeline completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Battery Digital Twin ML pipeline on real data.")
    parser.add_argument("--config", type=str, default=None, help="Path to battery_config.yaml")
    parser.add_argument(
        "--download-real",
        action="store_true",
        help="Re-download and convert the real public dataset into data/raw/.",
    )
    parser.add_argument("--source", type=str, default="nasa", help="Real dataset source (default: nasa)")
    parser.add_argument("--stride", type=int, default=3, help="Discharge cycle stride when downloading (default: 3)")
    args = parser.parse_args()
    run_all(
        config_path=args.config,
        download_real=args.download_real,
        source=args.source,
        cycle_stride=args.stride,
    )


if __name__ == "__main__":
    main()
