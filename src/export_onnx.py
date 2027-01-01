"""Export trained Hybrid ECM + GRU PyTorch model to ONNX + twin_config.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort
import torch

from src.config_loader import get_project_root, load_config
from src.ecm_model import ECMParameters
from src.train_gru import HybridECMGRU


def export_to_onnx(
    config_path: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
    parity_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Export models/gru_model.pt -> models/battery_twin.onnx and verify parity."""
    cfg = load_config(config_path)
    root = get_project_root()
    mod_path = Path(models_dir) if models_dir is not None else (root / "models")
    ckpt_path = mod_path / "gru_model.pt"
    ecm_path = mod_path / "ecm_params.json"
    onnx_path = mod_path / "battery_twin.onnx"
    twin_cfg_path = mod_path / "twin_config.json"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"GRU checkpoint not found: {ckpt_path}. Run training first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = HybridECMGRU(
        input_size=int(ckpt["input_size"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    window_len = int(ckpt["window_len"])
    input_size = int(ckpt["input_size"])
    opset = int(cfg["training"].get("onnx_opset", 17))
    dummy = torch.randn(2, window_len, input_size, dtype=torch.float32)

    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["features_window"],
        "output_names": ["predictions"],
        "dynamic_axes": {
            "features_window": {0: "batch_size"},
            "predictions": {0: "batch_size"},
        },
    }
    # PyTorch >= 2.5 defaults to dynamo exporter which can be strict on dynamic GRU;
    # prefer classic TorchScript ONNX export when available.
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    # Verify numerical parity between PyTorch and ONNX Runtime on random batch
    rng = np.random.default_rng(int(cfg["training"]["random_seed"]))
    test_np = rng.normal(0.0, 0.5, size=(16, window_len, input_size)).astype(np.float32)
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_np)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"features_window": test_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    if max_abs_diff > parity_tol:
        raise RuntimeError(
            f"ONNX vs PyTorch parity check failed: max_abs_diff={max_abs_diff:.3e} > tol={parity_tol:.1e}"
        )

    ecm_params = ECMParameters.load(ecm_path).to_dict() if ecm_path.exists() else {}
    twin_config = {
        "battery_config": cfg,
        "ecm_params": ecm_params,
        "feature_columns": ckpt["feature_columns"],
        "normalization": ckpt["normalization"],
        "window_len": window_len,
        "input_size": input_size,
        "onnx_model_file": onnx_path.name,
        "parity_max_abs_diff": max_abs_diff,
        "best_epoch": int(ckpt.get("best_epoch", 0)),
        "best_val_loss": float(ckpt.get("best_val_loss", 0.0)),
    }
    with twin_cfg_path.open("w", encoding="utf-8") as f:
        json.dump(twin_config, f, indent=2)

    print(
        f"[ONNX] Exported {onnx_path.name} (opset {opset}) & {twin_cfg_path.name} | "
        f"max |PT - ONNX| = {max_abs_diff:.3e} (tol {parity_tol:.1e}) [PASS]"
    )
    return {
        "onnx_path": onnx_path,
        "twin_config_path": twin_cfg_path,
        "max_abs_diff": max_abs_diff,
    }


if __name__ == "__main__":
    export_to_onnx()
