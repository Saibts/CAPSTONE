# AUV Battery Digital Twin ML Model

A **hardware-agnostic, config-driven** Python repository for modeling and predicting all **5 core battery parameters**:

- **Voltage** (`voltage_V`)
- **Current** (`current_A`)
- **State of Charge** (`soc`, 0–1)
- **Temperature** (`temp_C`)
- **State of Health** (`soh`, 0–1, displayed as 0–100%)

No battery chemistry, cell count, nominal capacity, voltage cutoff, motor/pump model, sensor chip, microcontroller, or enclosure size is hardcoded in source code. Every physical and dataset parameter lives in [`config/battery_config.yaml`](config/battery_config.yaml).

---

## Project Structure

```text
.
├── config/
│   └── battery_config.yaml       # Single source of truth for battery, thermal, logging, training, targets
├── data/
│   ├── raw/                      # Real or synthetic CSV discharge runs
│   └── processed/                # Engineered features, splits, scalers.json, predictions
├── models/
│   ├── ecm_params.json           # Fitted 1RC Thevenin ECM + thermal RC parameters
│   ├── baseline_xgb.pkl          # Tier 1: 1RC ECM + XGBoost residual model
│   ├── gru_model.pt              # Tier 2: PyTorch Hybrid ECM + GRU checkpoint
│   ├── battery_twin.onnx         # Exported ONNX model for deployment
│   └── twin_config.json          # Snapshot of battery config, ECM params, and normalization
├── reports/
│   ├── ocv_soc_curve.png
│   ├── heldout_dynamic_predictions.png
│   ├── soh_degradation_curve.png
│   ├── error_distribution.png
│   ├── training_curves.png
│   └── metrics_summary.json
├── src/
│   ├── config_loader.py          # Loads & validates config/battery_config.yaml
│   ├── generate_synthetic_data.py# Generic 1RC ECM + thermal physics simulator
│   ├── data_pipeline.py          # Column remapping, Coulomb-counting labels, features, run-based split
│   ├── ecm_model.py              # 1RC Thevenin ECM + thermal RC fitting & rollout
│   ├── train_baseline.py         # Tier 1: ECM + XGBoost residual model
│   ├── train_gru.py              # Tier 2: PyTorch Hybrid ECM + GRU model
│   ├── evaluate.py               # Metrics, config pass/fail checks, diagnostic plots
│   ├── export_onnx.py            # ONNX export + PyTorch parity check
│   ├── twin_interface.py         # Real-time BatteryDigitalTwin.step(...) API (ONNX + NumPy only)
│   └── run_all.py                # Single-command end-to-end runner
├── tests/
│   └── test_pipeline.py          # Unit & integration tests (pytest)
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the entire pipeline end-to-end
python -m src.run_all

# 4. Run automated verification tests
pytest

# 5. Launch the interactive web dashboard (uses ONNX Runtime directly)
uvicorn src.web_app:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 in your browser
```

On the first run (when `data/raw/` is empty), the pipeline automatically generates placeholder synthetic discharge runs covering all 4 profile types (`rest_ocv`, `steady_run`, `dynamic_mission`, `sealed_thermal`) across multiple aging levels (100%, 90%, 85%, 80% SoH).

---

## Real-Time Inference Example

```python
from src.twin_interface import BatteryDigitalTwin

twin = BatteryDigitalTwin(model_dir="models", initial_soc=1.0, initial_soh=1.0, cycle_count=0)

state = twin.step(
    current_A=3.5,
    dt_s=1.0,
    ambient_temp_C=22.0,
    measured_voltage_V=11.4,  # Optional: enables live lagged R0 health tracking
)
print(state)
# {
#   "voltage_V": ...,
#   "current_A": 3.5,
#   "soc": ...,
#   "temp_C": ...,
#   "soh": ...,
#   "remaining_time_s": ...,
#   "cutoff_warning": False,
#   "health_warning": False,
# }
```

---

## Beginner Guide: Switching From Placeholder to Real Hardware

### (a) Edit `config/battery_config.yaml` once your battery and sensors are chosen

All values currently in `config/battery_config.yaml` are **placeholder defaults**. Once you finalize your hardware, update:

1. **`battery:`**
   - `name`, `chemistry`: labels for your pack (e.g., `"auv_pack_revA"`, `"lifepo4"`).
   - `v_full`, `v_nominal`, `v_cutoff`: pack full-charge, nominal, and safe cutoff voltages [V].
   - `initial_capacity_ah`: rated fresh capacity [Ah].
   - `coulombic_efficiency`: typically `0.98–0.995` for Li-ion/LiFePO4.
   - `max_temp_c` and `soh_warning_threshold`: safety thresholds for runtime warnings.
2. **`thermal:`**
   - `ambient_temp_c`: typical water/air test temperature [°C].
   - `thermal_resistance_k_per_w` and `thermal_capacitance_j_per_k`: starting guesses (re-fitted automatically during training).
   - `enclosure_sealed`: `true` for a closed, unventilated AUV housing.
3. **`logging:`**
   - `sample_rate_hz`: your logger's recording rate.
   - `column_mapping`: map **your CSV's column names** to the internal canonical schema.
   - `current_discharge_sign`: set to `1` if discharge current is positive, or `-1` if your logger records discharge as negative.
4. **`training:`**
   - `val_run_ids` and `test_run_ids`: list the exact `run_id` names to hold out strictly by run (always include at least one `dynamic_mission` run, one `sealed_thermal` run, and one aged `< 100% SoH` run in `test_run_ids`).
5. **`targets:`**
   - Pass/fail error limits (`max_voltage_rmse_v`, `max_soc_mae`, `max_temp_rmse_c`, `max_soh_mae`).

### (b) Drop real CSV logs (or NASA/CALCE datasets) into `data/raw/`

Each CSV should represent one or more full discharge runs (ideally from `v_full` down to `v_cutoff`) with these **canonical columns**:

- **Required:** `run_id`, `timestamp_s`, `voltage_V`, `current_A`, `temp_C`
  *(If `run_id` is absent, the filename stem is used automatically.)*
- **Optional:** `cycle_count`, `load_level`, `aux_load_active`
  *(Missing optional columns default cleanly to `0`, `"unknown"`, `0`.)*

If your logger or public dataset (like NASA or CALCE) uses different headers—for example `Time`, `Voltage_measured`, `Current_measured`, `Temperature_measured`—you do **not** need to rename the CSV columns manually. Just update `logging.column_mapping` in `config/battery_config.yaml`:

```yaml
logging:
  current_discharge_sign: -1   # Example: NASA dataset records discharge as negative
  column_mapping:
    run_id: "cycle_id"
    timestamp_s: "Time"
    voltage_V: "Voltage_measured"
    current_A: "Current_measured"
    temp_C: "Temperature_measured"
```

> **Note:** Ground-truth `soc` is labeled per run via Coulomb counting using each run's measured capacity `Q_measured`, and `soh` is labeled as `Q_measured / initial_capacity_ah`. For accurate labels on real logs, record full discharges starting near 100% SoC down to `v_cutoff`. Remove old synthetic CSVs from `data/raw/` before training on real data.

### (c) Retrain and re-export everything with one command

```bash
python -m src.run_all
```

This single command automatically:
1. Loads your CSVs from `data/raw/` (skipping synthetic generation when CSVs are present),
2. Remaps columns, engineers causal features, splits strictly by `run_id`, and fits the 1RC ECM + thermal RC model on training runs only,
3. Trains Tier 1 (`ECM + XGBoost`) and Tier 2 (`Hybrid ECM + GRU`),
4. Evaluates both models against your `targets:` thresholds and saves all 5 plots to `reports/`,
5. Exports `models/battery_twin.onnx` + `models/twin_config.json` and verifies ONNX vs PyTorch parity (`<= 1e-4`).

To regenerate fresh synthetic smoke-test data later, run:

```bash
python -m src.run_all --force-synthetic
```

---

## Real Dataset Mode (NASA PCoE 18650 — Active Default)

Training now uses **real public battery measurements** from the **NASA Ames PCoE Li-ion Battery Aging Dataset** (`B0005`, `B0006`, `B0007`, `B0018` — 212 real discharge runs, 56,869 rows, zero synthetic data used for training).

```bash
# Download & convert NASA PCoE dataset (already done and cached in data/external/nasa/)
python -m src.download_real_data --stride 3

# Run the full real-data pipeline end-to-end
python -m src.run_all
```

### Strict Cross-Cell Split (`run_id` isolation, zero leakage)
- **Train:** `B0005` (56 runs) + `B0007` (56 runs) — 31,201 rows
- **Val:** `B0006` (56 runs) — 14,835 rows *(unseen physical cell)*
- **Test:** `B0018` (44 runs) — 10,833 rows *(unseen physical cell)*

### Real-Data Held-Out Test Metrics (Unseen Cell `B0018`)

| Metric | Target | Tier 1: ECM + XGBoost | Tier 2: Hybrid ECM + GRU *(ONNX)* |
| :--- | :---: | :---: | :---: |
| **Voltage RMSE [V]** | `<= 0.035` | `0.08674` (FAIL) | `0.10518` (FAIL) |
| **Voltage MAE [V]** | — | `0.04450` | `0.05083` |
| **Current [A]** *(load input)* | — | mean `1.992 A` | mean `1.992 A` |
| **SoC MAE [0–1]** | `<= 0.020` | `0.02730` (FAIL) | `0.04122` (FAIL) |
| **Temp RMSE [°C]** | `<= 1.000` | **`0.60175` (PASS)** | **`0.49095` (PASS)** |
| **SoH MAE [0–1]** | `<= 0.020` | `0.03710` (FAIL) | `0.06117` (FAIL) |
| **ONNX vs PyTorch max \|diff\|** | `<= 1e-4` | — | **`1.192e-07` (PASS)** |

**Dataset Caveats (Single-Cell vs Torpedo AUV Pack):**
- NASA PCoE cells are **single 18650 cells** (`4.2 V` full / `3.7 V` nominal / `2.0 Ah`), constant `~2 A` discharge at `24 °C` chamber temperature (~9–12 s sampling), whereas your provisional Torpedo AUV pack is **3S LiPo** (`12.6 V / 11.1 V / 9.9 V`, `2.2 Ah`, dynamic pump+servo loads in a sealed pod, `10 Hz` ESP32 logging).
- Different cells degrade at noticeably different rates (`B0018` ages faster per cycle than `B0005`/`B0007`), so zero-shot cross-cell `SoH` error (~3.7–6.1%) cascades into the steep `2.5 V` cutoff knee (`V_MAE` is only `0.045–0.051 V`).
- Switching to your real **3S LiPo Torpedo AUV** logs requires **zero code edits**: swap the CSVs in `data/raw/`, restore the 3S LiPo values under `battery:` / `thermal:` / `logging:` in `config/battery_config.yaml` (preserved under `hardware_context:`), and re-run `python -m src.run_all`.
