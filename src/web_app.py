"""FastAPI web server wrapping the AUV Battery Digital Twin (ONNX Runtime)."""

from __future__ import annotations

import io
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config_loader import get_project_root, load_config
from src.twin_interface import BatteryDigitalTwin

ROOT = get_project_root()
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
WEB_DIR = ROOT / "web"

app = FastAPI(
    title="AUV Battery Digital Twin",
    description="Hardware-agnostic, config-driven real-time battery digital twin powered by ONNX Runtime.",
    version="0.1.0",
)

# Mount generated plots and static frontend assets
if REPORTS_DIR.exists():
    app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# In-memory stateful twin sessions keyed by session_id
_SESSIONS: Dict[str, Dict[str, Any]] = {}


def _get_or_create_session(session_id: str) -> Dict[str, Any]:
    if session_id not in _SESSIONS:
        twin = BatteryDigitalTwin(model_dir=MODELS_DIR)
        _SESSIONS[session_id] = {
            "twin": twin,
            "t_s": 0.0,
            "history": [],
        }
    return _SESSIONS[session_id]


class ResetRequest(BaseModel):
    session_id: str = Field(default="default")
    initial_soc: float = Field(default=1.0, ge=0.0, le=1.0)
    initial_soh: float = Field(default=1.0, ge=0.2, le=1.0)
    cycle_count: float = Field(default=0.0, ge=0.0)
    initial_temp_c: Optional[float] = None
    enclosure_sealed: bool = False


class StepRequest(BaseModel):
    session_id: str = Field(default="default")
    current_A: float = Field(ge=0.0, le=200.0)
    dt_s: float = Field(default=1.0, gt=0.0, le=60.0)
    ambient_temp_C: float = Field(default=22.0, ge=-20.0, le=80.0)
    aux_load_active: int = Field(default=0, ge=0, le=1)
    measured_voltage_V: Optional[float] = None
    steps: int = Field(default=1, ge=1, le=600)


class PresetRequest(BaseModel):
    session_id: str = Field(default="default")
    profile: str = Field(default="dynamic_mission")
    duration_s: int = Field(default=600, ge=30, le=3600)
    ambient_temp_C: float = Field(default=22.0, ge=-20.0, le=80.0)
    initial_soc: float = Field(default=1.0, ge=0.0, le=1.0)
    initial_soh: float = Field(default=1.0, ge=0.2, le=1.0)
    cycle_count: float = Field(default=0.0, ge=0.0)
    enclosure_sealed: bool = False


@app.get("/", response_class=HTMLResponse)
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend web/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    onnx_exists = (MODELS_DIR / "battery_twin.onnx").exists()
    cfg_exists = (MODELS_DIR / "twin_config.json").exists()
    return {
        "status": "ok" if (onnx_exists and cfg_exists) else "missing_model",
        "onnx_ready": onnx_exists,
        "config_ready": cfg_exists,
    }


@app.get("/api/config")
def get_twin_config() -> Dict[str, Any]:
    twin_cfg_path = MODELS_DIR / "twin_config.json"
    if not twin_cfg_path.exists():
        raise HTTPException(status_code=404, detail="models/twin_config.json not found.")
    with twin_cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    metrics_path = REPORTS_DIR / "metrics_summary.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="reports/metrics_summary.json not found.")
    with metrics_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    plots = [
        {"file": "ocv_soc_curve.png", "title": "OCV–SoC Curve (Fitted 1RC ECM)"},
        {"file": "heldout_dynamic_predictions.png", "title": "Held-Out Dynamic Mission Predictions"},
        {"file": "soh_degradation_curve.png", "title": "SoH Degradation & Internal Resistance Growth"},
        {"file": "error_distribution.png", "title": "Test Set Error Distributions"},
        {"file": "training_curves.png", "title": "Hybrid ECM+GRU Training Curves"},
    ]
    data["plots"] = [p for p in plots if (REPORTS_DIR / p["file"]).exists()]
    return data


@app.get("/api/state")
def get_state(session_id: str = "default") -> Dict[str, Any]:
    sess = _get_or_create_session(session_id)
    return {
        "session_id": session_id,
        "t_s": sess["t_s"],
        "history": sess["history"][-400:],
        "latest": sess["history"][-1] if sess["history"] else None,
        "enclosure_sealed": sess["twin"].enclosure_sealed,
    }


@app.post("/api/reset")
def reset_twin(req: ResetRequest) -> Dict[str, Any]:
    twin = BatteryDigitalTwin(
        model_dir=MODELS_DIR,
        enclosure_sealed=req.enclosure_sealed,
        initial_soc=req.initial_soc,
        initial_soh=req.initial_soh,
        cycle_count=req.cycle_count,
        initial_temp_c=req.initial_temp_c,
    )
    _SESSIONS[req.session_id] = {
        "twin": twin,
        "t_s": 0.0,
        "history": [],
    }
    return {"status": "reset", "session_id": req.session_id, "t_s": 0.0, "history": []}


@app.post("/api/step")
def step_twin(req: StepRequest) -> Dict[str, Any]:
    sess = _get_or_create_session(req.session_id)
    twin: BatteryDigitalTwin = sess["twin"]
    records: List[Dict[str, Any]] = []
    for _ in range(req.steps):
        out = twin.step(
            current_A=req.current_A,
            dt_s=req.dt_s,
            ambient_temp_C=req.ambient_temp_C,
            aux_load_active=req.aux_load_active,
            measured_voltage_V=req.measured_voltage_V,
        )
        sess["t_s"] += req.dt_s
        rec = {"t_s": round(sess["t_s"], 2), **out}
        sess["history"].append(rec)
        records.append(rec)
    # Cap stored history to keep memory bounded
    if len(sess["history"]) > 4000:
        sess["history"] = sess["history"][-4000:]
    return {
        "session_id": req.session_id,
        "t_s": sess["t_s"],
        "latest": records[-1],
        "records": records,
    }


@app.post("/api/simulate_preset")
def simulate_preset(req: PresetRequest) -> Dict[str, Any]:
    """Run a realistic preset mission profile through the ONNX digital twin."""
    cfg = load_config()
    cap_ah = float(cfg["battery"]["initial_capacity_ah"])
    sealed = req.enclosure_sealed or (req.profile == "sealed_thermal")

    twin = BatteryDigitalTwin(
        model_dir=MODELS_DIR,
        enclosure_sealed=sealed,
        initial_soc=req.initial_soc,
        initial_soh=req.initial_soh,
        cycle_count=req.cycle_count,
        initial_temp_c=req.ambient_temp_C,
    )

    rng = np.random.default_rng(42)
    history: List[Dict[str, Any]] = []
    dt = max(1.0, 1.0 / float(cfg["logging"]["sample_rate_hz"]))
    n_steps = max(10, int(round(req.duration_s / dt)))
    t = 0.0
    cur_c = 0.65
    aux_on = 0
    for idx in range(n_steps):
        if req.profile == "steady_low":
            cur_c, aux_on = 0.35, 0
        elif req.profile == "steady_high":
            cur_c, aux_on = 1.05, 1 if (idx % max(2, int(round(120 / dt))) < max(1, int(round(20 / dt)))) else 0
        elif req.profile == "rest_ocv":
            period = max(4, int(round(180 / dt)))
            pulse = max(2, int(round(110 / dt)))
            cur_c, aux_on = (0.70, 0) if (idx % period) < pulse else (0.0, 0)
        else:  # dynamic_mission or sealed_thermal
            step_period = max(1, int(round(45 / dt)))
            if idx % step_period == 0:
                cur_c = float(rng.choice([0.10, 0.35, 0.65, 0.95, 1.20], p=[0.1, 0.25, 0.3, 0.25, 0.1]))
                aux_on = int(rng.random() < 0.35)
            cur_c = max(0.0, cur_c)
        cur_a = (cur_c + (0.12 if aux_on else 0.0)) * cap_ah
        out = twin.step(
            current_A=cur_a,
            dt_s=dt,
            ambient_temp_C=req.ambient_temp_C,
            aux_load_active=aux_on,
        )
        t += dt
        rec = {"t_s": round(t, 2), **out}
        history.append(rec)
        if out["cutoff_warning"] and out["soc"] <= 0.01:
            break

    _SESSIONS[req.session_id] = {"twin": twin, "t_s": t, "history": history}

    # Downsample chart payload smoothly if very long
    stride = max(1, len(history) // 500)
    return {
        "session_id": req.session_id,
        "profile": req.profile,
        "enclosure_sealed": sealed,
        "t_s": t,
        "total_steps": len(history),
        "latest": history[-1],
        "history": history[::stride],
    }


def _classify_battery_status(
    mean_soh: float,
    soh_warn_th: float,
    max_temp_c: float,
    max_pred_temp_c: float,
    cycle_count: float,
) -> Dict[str, Any]:
    """Classify overall battery condition from predicted SoH and safety thresholds."""
    if mean_soh >= 0.95:
        label, level = "Fresh", "fresh"
        detail = "Like-new capacity & low degradation"
    elif mean_soh >= 0.88:
        label, level = "Good", "good"
        detail = "Healthy operating condition"
    elif mean_soh >= soh_warn_th:
        label, level = "Aging", "aging"
        detail = f"Moderate wear (warn below {soh_warn_th * 100:.0f}% SoH)"
    else:
        label, level = "Degraded", "degraded"
        detail = f"Below {soh_warn_th * 100:.0f}% SoH threshold — consider replacing"

    thermal_warning = bool(max_pred_temp_c >= max_temp_c)
    if thermal_warning:
        detail = f"{detail} · Peak temp {max_pred_temp_c:.1f} °C >= {max_temp_c:.0f} °C"

    return {
        "battery_status": label,
        "battery_status_level": level,
        "battery_status_detail": detail,
        "thermal_warning": thermal_warning,
        "soh_warning_threshold": float(soh_warn_th),
        "max_temp_c": float(max_temp_c),
        "cycle_count": float(cycle_count),
    }


@app.post("/api/predict_csv")
async def predict_csv(
    file: UploadFile = File(...),
    enclosure_sealed: bool = False,
    initial_soc: float = 1.0,
    initial_soh: float = 1.0,
    cycle_count: Optional[float] = None,
) -> Dict[str, Any]:
    """Run the ONNX digital twin over an uploaded CSV discharge run."""
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    cfg = load_config()
    col_map = cfg["logging"]["column_mapping"]
    rename_dict = {src: canon for canon, src in col_map.items() if src in df.columns}
    df = df.rename(columns=rename_dict)

    if "timestamp_s" not in df.columns or "current_A" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=(
                "CSV must contain at least 'timestamp_s' and 'current_A' "
                f"(or their mapped names in config/battery_config.yaml). Got: {list(df.columns)}"
            ),
        )

    sign = int(cfg["logging"].get("current_discharge_sign", 1))
    df["timestamp_s"] = pd.to_numeric(df["timestamp_s"], errors="coerce")
    df["current_A"] = pd.to_numeric(df["current_A"], errors="coerce") * sign
    df = df.dropna(subset=["timestamp_s", "current_A"]).sort_values("timestamp_s").reset_index(drop=True)
    if len(df) < 2:
        raise HTTPException(status_code=400, detail="CSV has fewer than 2 valid rows.")

    has_v = "voltage_V" in df.columns
    has_t = "temp_C" in df.columns
    if has_v:
        df["voltage_V"] = pd.to_numeric(df["voltage_V"], errors="coerce")
    if has_t:
        df["temp_C"] = pd.to_numeric(df["temp_C"], errors="coerce")

    amb_temp = (
        float(np.nanmedian(df["temp_C"].iloc[: min(10, len(df))]))
        if has_t and df["temp_C"].notna().any()
        else float(cfg["thermal"]["ambient_temp_c"])
    )
    # If the user explicitly provides cycle_count, honor it as a manual override.
    # Otherwise auto-read cycle_count from the CSV (or default to 0.0 if absent).
    if cycle_count is not None:
        cyc = float(max(0.0, cycle_count))
        cycle_source = "manual"
    elif "cycle_count" in df.columns:
        csv_cyc_vals = pd.to_numeric(df["cycle_count"], errors="coerce").dropna()
        if len(csv_cyc_vals) > 0:
            cyc = float(max(0.0, csv_cyc_vals.iloc[0]))
            cycle_source = "csv"
        else:
            cyc = 0.0
            cycle_source = "default"
    else:
        cyc = 0.0
        cycle_source = "default"
    sealed_auto = enclosure_sealed or ("sealed" in (file.filename or "").lower())

    # If a real run has actual voltage/capacity, infer nominal SoH only for diagnostics (NOT fed to twin unless requested)
    twin = BatteryDigitalTwin(
        model_dir=MODELS_DIR,
        enclosure_sealed=sealed_auto,
        initial_soc=initial_soc,
        initial_soh=initial_soh,
        cycle_count=cyc,
        initial_temp_c=amb_temp,
    )

    ts = df["timestamp_s"].to_numpy(dtype=np.float64)
    dt_arr = np.diff(ts, prepend=ts[0])
    dt_arr = np.where(dt_arr < 0.0, 0.0, dt_arr)
    cur_arr = df["current_A"].to_numpy(dtype=np.float64)
    aux_arr = (
        pd.to_numeric(df["aux_load_active"], errors="coerce").fillna(0).astype(int).to_numpy()
        if "aux_load_active" in df.columns
        else np.zeros(len(df), dtype=int)
    )
    v_arr = df["voltage_V"].to_numpy(dtype=np.float64) if has_v else None
    t_arr = df["temp_C"].to_numpy(dtype=np.float64) if has_t else None

    rows: List[Dict[str, Any]] = []
    for i in range(len(df)):
        meas_v = float(v_arr[i]) if (v_arr is not None and np.isfinite(v_arr[i])) else None
        out = twin.step(
            current_A=float(max(0.0, cur_arr[i])),
            dt_s=float(dt_arr[i]),
            ambient_temp_C=amb_temp,
            aux_load_active=int(aux_arr[i]),
            measured_voltage_V=meas_v,
        )
        row = {
            "t_s": float(ts[i] - ts[0]),
            "current_A": float(cur_arr[i]),
            "pred_voltage_V": out["voltage_V"],
            "pred_soc": out["soc"],
            "pred_temp_C": out["temp_C"],
            "pred_soh": out["soh"],
            "remaining_time_s": out["remaining_time_s"],
            "cutoff_warning": out["cutoff_warning"],
            "health_warning": out["health_warning"],
        }
        if v_arr is not None and np.isfinite(v_arr[i]):
            row["actual_voltage_V"] = float(v_arr[i])
        if t_arr is not None and np.isfinite(t_arr[i]):
            row["actual_temp_C"] = float(t_arr[i])
        rows.append(row)

    pred_df = pd.DataFrame(rows)
    mean_soh = float(pred_df["pred_soh"].mean())
    max_temp_pred = float(pred_df["pred_temp_C"].max())
    soh_warn_th = float(cfg["battery"]["soh_warning_threshold"])
    max_temp_cfg = float(cfg["battery"]["max_temp_c"])
    status_info = _classify_battery_status(
        mean_soh=mean_soh,
        soh_warn_th=soh_warn_th,
        max_temp_c=max_temp_cfg,
        max_pred_temp_c=max_temp_pred,
        cycle_count=cyc,
    )

    # Actual CSV battery health via Coulomb counting (matches src/data_pipeline.py)
    q_measured_ah = float(np.sum(np.maximum(cur_arr, 0.0) * dt_arr / 3600.0))
    cap_ah = max(float(cfg["battery"]["initial_capacity_ah"]), 1e-6)
    v_cut_cfg = float(cfg["battery"]["v_cutoff"])
    v_nom_cfg = float(cfg["battery"]["v_nominal"])
    is_full_discharge = False
    if v_arr is not None and np.isfinite(v_arr).any():
        v_valid = v_arr[np.isfinite(v_arr)]
        is_full_discharge = bool(v_valid.max() >= v_nom_cfg and v_valid.min() <= v_cut_cfg + 0.35 and q_measured_ah > 0.05 * cap_ah)

    actual_info: Dict[str, Any] = {
        "q_measured_ah": q_measured_ah,
        "is_full_discharge": is_full_discharge,
    }
    if is_full_discharge:
        actual_soh = float(np.clip(q_measured_ah / cap_ah, 0.0, 1.0))
        max_temp_actual = (
            float(np.nanmax(t_arr))
            if (t_arr is not None and np.isfinite(t_arr).any())
            else max_temp_pred
        )
        act_status = _classify_battery_status(
            mean_soh=actual_soh,
            soh_warn_th=soh_warn_th,
            max_temp_c=max_temp_cfg,
            max_pred_temp_c=max_temp_actual,
            cycle_count=cyc,
        )
        actual_info.update({
            "actual_soh": actual_soh,
            "actual_battery_status": act_status["battery_status"],
            "actual_battery_status_level": act_status["battery_status_level"],
            "actual_battery_status_detail": act_status["battery_status_detail"],
        })

    summary: Dict[str, Any] = {
        "filename": file.filename,
        "n_rows": int(len(pred_df)),
        "duration_s": float(ts[-1] - ts[0]),
        "enclosure_sealed": sealed_auto,
        "cycle_count": cyc,
        "cycle_source": cycle_source,
        "ambient_temp_C": amb_temp,
        "mean_pred_soh": mean_soh,
        "end_pred_soc": float(pred_df["pred_soc"].iloc[-1]),
        "max_pred_temp_C": max_temp_pred,
        "min_pred_voltage_V": float(pred_df["pred_voltage_V"].min()),
        **status_info,
        **actual_info,
    }

    if "actual_voltage_V" in pred_df.columns:
        v_err = pred_df["pred_voltage_V"] - pred_df["actual_voltage_V"]
        summary["voltage_rmse_v"] = float(np.sqrt(np.mean(v_err ** 2)))
        summary["voltage_mae_v"] = float(np.mean(np.abs(v_err)))
    if "actual_temp_C" in pred_df.columns:
        t_err = pred_df["pred_temp_C"] - pred_df["actual_temp_C"]
        summary["temp_rmse_c"] = float(np.sqrt(np.mean(t_err ** 2)))
        summary["temp_mae_c"] = float(np.mean(np.abs(t_err)))

    # Cache downloadable CSV result under a short token
    dl_id = str(uuid.uuid4())[:8]
    _SESSIONS[f"csv_{dl_id}"] = {"csv_bytes": pred_df.to_csv(index=False).encode("utf-8"), "filename": f"pred_{file.filename}"}
    summary["download_id"] = dl_id

    stride = max(1, len(rows) // 450)
    return {"summary": summary, "series": rows[::stride]}


@app.get("/api/download_csv/{download_id}")
def download_csv(download_id: str) -> StreamingResponse:
    item = _SESSIONS.get(f"csv_{download_id}")
    if not item:
        raise HTTPException(status_code=404, detail="Download not found or expired.")
    return StreamingResponse(
        io.BytesIO(item["csv_bytes"]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{item["filename"]}"'},
    )
