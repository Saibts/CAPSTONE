# AUV Battery Digital Twin — Saved Session Summary

**Conversation ID:** `84a9d762-4147-4abb-b8d2-463b5d05a250`
**Workspace:** `D:\academics\capstone`
**Saved:** 2027-01-01

## Current State
- **Architecture:** Hardware-agnostic, config-driven **Physics + ML Hybrid Digital Twin** predicting all 5 battery parameters (`voltage_V`, `current_A`, `soc`, `temp_C`, `soh`).
- **Models Used (NOT Random Forest):**
  1. **1RC Thevenin ECM + Thermal RC** (`src/ecm_model.py` -> `models/ecm_params.json`, fitted via nonlinear least squares on training cells only)
  2. **XGBoost** (`src/train_baseline.py` -> `models/baseline_xgb.pkl`, Tier 1 gradient-boosted trees baseline)
  3. **PyTorch Hybrid ECM + GRU** (`src/train_gru.py` -> `models/gru_model.pt` -> exported to `models/battery_twin.onnx`, Tier 2 primary model running live on the website; 1-layer GRU, hidden=32, window=15, Huber loss for voltage + MSE for `soc`/`temp_C`/`soh`)
- **Active Dataset (Real Public Data, Zero Synthetic Data in Training):**
  - **NASA Ames PCoE Li-ion Battery Aging Dataset** (`B0005`, `B0006`, `B0007`, `B0018`; 212 real discharge CSVs, 56,869 rows, downloaded via `src/download_real_data.py`).
  - Strict cross-cell split: Train=`B0005` + `B0007` (112 runs), Val=`B0006` (56 runs), Test=`B0018` (44 runs).
- **Real-Data Test Metrics (Unseen Cell `B0018`):**
  - **ECM+XGBoost:** `V_RMSE=0.08674 V`, `SoC_MAE=0.02730`, `Temp_RMSE=0.60175 C [PASS]`, `SoH_MAE=0.03710`
  - **Hybrid ECM+GRU (ONNX):** `V_RMSE=0.10518 V`, `SoC_MAE=0.04122`, `Temp_RMSE=0.49095 C [PASS]`, `SoH_MAE=0.06117`
  - **ONNX vs PyTorch parity:** `1.192e-07` (`<= 1e-4` **PASS**)
  - **Tests:** `pytest -v` -> **11/11 passed**

## Web Dashboard (4 Tabs, 100% Offline)
- Start: `uvicorn src.web_app:app --host 127.0.0.1 --port 8000` (inside `.venv`)
- URL: `http://127.0.0.1:8000`
- Tabs: **Live Twin Simulator**, **CSV Run Predictor**, **Model Metrics & Plots**, **Battery Config**
- Current inputs in **Live Twin Simulator** are manual/preset (ready for live ESP32 + INA226 + DS18B20 streaming to `POST /api/step` once hardware is built).

## Provisional Future Hardware (Stored Under `hardware_context:` in `config/battery_config.yaml`)
- Torpedo AUV: 500 mm length, Ø180 mm frame, Ø190 mm flange, 6 PETG sections, Ø75×255 mm sealed pod, ₹25,000 budget
- Battery placeholder: 3S LiPo (`12.6 / 11.1 / 9.9 V`, `2.2 Ah`, `55 °C` max, XT60)
- Logger/sensors: ESP32 DevKit (10 Hz CSV: `timestamp_s, voltage_V, current_A, temp_C, pump_pwm, servo_active`) + INA226 + DS18B20 (auto-resampled to modeling rate in `src/data_pipeline.py`)
- Loads: 12 V 500 GPH bilge pump (BTS7960) + 4 X-fin servos + MPU9250 + MS5837-30BA + leak sensor

## Key Reference Files
- Full model summary: `MODEL_SUMMARY.txt`
- Setup & real-hardware swap guide: `README.md`
- Single source of truth config: `config/battery_config.yaml`
- Pipeline runner: `python -m src.run_all`
- Reports & plots: `reports/*.png`, `reports/metrics_summary.json`
