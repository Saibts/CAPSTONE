"""Real-time inference API for the AUV Battery Digital Twin.

Loads models/battery_twin.onnx and models/twin_config.json with zero PyTorch
dependency at runtime (uses ONNX Runtime + NumPy only).
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import numpy as np
import onnxruntime as ort

from src.config_loader import get_project_root
from src.ecm_model import ECMParameters, effective_resistances, eval_ocv


class BatteryDigitalTwin:
    """Hardware-agnostic stateful real-time battery digital twin."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        onnx_path: Optional[str | Path] = None,
        config_path: Optional[str | Path] = None,
        enclosure_sealed: Optional[bool] = None,
        initial_soc: float = 1.0,
        initial_soh: float = 1.0,
        cycle_count: float = 0.0,
        initial_temp_c: Optional[float] = None,
    ) -> None:
        base_dir = Path(model_dir) if model_dir is not None else (get_project_root() / "models")
        cfg_file = Path(config_path) if config_path is not None else (base_dir / "twin_config.json")
        if not cfg_file.exists():
            raise FileNotFoundError(f"Twin config not found: {cfg_file}. Run `python -m src.run_all` first.")

        with cfg_file.open("r", encoding="utf-8") as f:
            self.twin_cfg: Dict[str, Any] = json.load(f)

        self.cfg: Dict[str, Any] = self.twin_cfg["battery_config"]
        self.norm: Dict[str, float] = self.twin_cfg["normalization"]
        self.feature_columns = list(self.twin_cfg["feature_columns"])
        self.window_len = int(self.twin_cfg["window_len"])
        self.ecm = ECMParameters.from_dict(self.twin_cfg["ecm_params"])

        onnx_file = Path(onnx_path) if onnx_path is not None else (base_dir / self.twin_cfg["onnx_model_file"])
        if not onnx_file.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_file}.")
        self.session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

        self.enclosure_sealed = (
            bool(self.cfg["thermal"]["enclosure_sealed"]) if enclosure_sealed is None else bool(enclosure_sealed)
        )
        self.reset(
            initial_soc=initial_soc,
            initial_soh=initial_soh,
            cycle_count=cycle_count,
            initial_temp_c=initial_temp_c,
        )

    def reset(
        self,
        initial_soc: float = 1.0,
        initial_soh: float = 1.0,
        cycle_count: float = 0.0,
        initial_temp_c: Optional[float] = None,
    ) -> None:
        """Reset internal ECM, ring buffer, and health tracking states."""
        amb_ref = float(self.cfg["thermal"]["ambient_temp_c"])
        self._soc = float(np.clip(initial_soc, 0.0, 1.0))
        self._v_rc1 = 0.0
        self._temp_c = float(amb_ref if initial_temp_c is None else initial_temp_c)
        self._ah_discharged = (1.0 - self._soc) * self.ecm.initial_capacity_ah
        self._prev_current: Optional[float] = None
        self._prev_voltage_meas: Optional[float] = None
        self._cycle_count = float(max(0.0, cycle_count))
        self._soh_state = float(np.clip(initial_soh, 0.2, 1.0))
        self._r0_ratio_est = float(1.0 + self.ecm.r0_aging_slope * max(0.0, 1.0 - self._soh_state))

        fs = float(self.cfg["logging"]["sample_rate_hz"])
        roll_n = max(2, int(round(float(self.cfg["logging"].get("rolling_stats_seconds", 5)) * fs)))
        self._i_hist: Deque[float] = deque(maxlen=roll_n)
        self._feat_buf: Deque[np.ndarray] = deque(maxlen=self.window_len)
        self._avg_discharge_a = max(0.2 * self.ecm.initial_capacity_ah, 1e-3)

    def set_cycle_count(self, cycle_count: float) -> None:
        """Update cumulative cycle count used for health inference."""
        self._cycle_count = float(max(0.0, cycle_count))

    def set_soh(self, soh: float) -> None:
        """Manually calibrate SoH state (also updates internal R0 ratio prior)."""
        self._soh_state = float(np.clip(soh, 0.2, 1.0))
        self._r0_ratio_est = float(1.0 + self.ecm.r0_aging_slope * max(0.0, 1.0 - self._soh_state))

    def _update_r0_from_measurement(self, current_a: float, measured_voltage_v: float) -> None:
        """Optional closed-loop lagged R0 estimator update when live voltage is available."""
        if self._prev_current is not None and self._prev_voltage_meas is not None:
            min_step_a = float(self.cfg["logging"].get("min_step_current_c_rate", 0.12)) * self.ecm.initial_capacity_ah
            alpha = float(self.cfg["logging"].get("r0_ewma_alpha", 0.15))
            di = current_a - self._prev_current
            dv = measured_voltage_v - self._prev_voltage_meas
            if abs(di) >= min_step_a:
                r0_step = -dv / di
                r0_ref = max(self.ecm.r0_new_ohm, 1e-6)
                if 0.2 * r0_ref <= r0_step <= 6.0 * r0_ref:
                    ratio_sample = r0_step / r0_ref
                    self._r0_ratio_est = float((1.0 - alpha) * self._r0_ratio_est + alpha * ratio_sample)
        self._prev_voltage_meas = float(measured_voltage_v)

    def step(
        self,
        current_A: float,
        dt_s: float,
        ambient_temp_C: float,
        aux_load_active: int = 0,
        measured_voltage_V: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Advance the digital twin by one time step and return all 5 battery states + alerts."""
        cur_i = float(current_A)
        dt = float(max(0.0, dt_s))
        amb = float(ambient_temp_C)

        # Save strictly lagged R0 ratio for current step's feature vector
        r0_ratio_feat = float(np.clip(self._r0_ratio_est, 0.2, 6.0))

        # 1) Advance open-loop nominal 1RC ECM + thermal RC model
        r0, r1 = effective_resistances(self.ecm, self._temp_c, soh=1.0)
        tau_base = max(self.ecm.r1_new_ohm * self.ecm.c1_f, 1e-3)
        c1 = tau_base / max(float(r1), 1e-6)
        r_th = self.ecm.thermal_resistance_k_per_w * (
            self.ecm.sealed_resistance_multiplier if self.enclosure_sealed else 1.0
        )
        c_th = max(self.ecm.thermal_capacitance_j_per_k, 1.0)
        cap_c = max(self.ecm.initial_capacity_ah * 3600.0, 1e-6)

        if dt > 0.0:
            dq = (
                cur_i * dt / self.ecm.coulombic_efficiency
                if cur_i >= 0.0
                else cur_i * dt * self.ecm.coulombic_efficiency
            )
            self._soc = float(np.clip(self._soc - dq / cap_c, 0.0, 1.0))
            self._ah_discharged += max(cur_i, 0.0) * dt / 3600.0

            exp_term = float(np.exp(-dt / max(float(r1) * c1, 1e-6)))
            self._v_rc1 = float(self._v_rc1 * exp_term + float(r1) * cur_i * (1.0 - exp_term))

            t_k = self._temp_c + 273.15
            q_gen = (cur_i ** 2) * float(r0) + (self._v_rc1 ** 2) / max(float(r1), 1e-6) + cur_i * t_k * self.ecm.entropic_coeff_v_per_k
            q_loss = (self._temp_c - amb) / max(r_th, 1e-6)
            self._temp_c = float(self._temp_c + (q_gen - q_loss) * (dt / c_th))

        ecm_voc = float(eval_ocv(self.ecm, self._soc))
        ecm_voltage = float(ecm_voc - cur_i * float(r0) - self._v_rc1)

        # 2) Causal rolling statistics & normalized feature vector
        self._i_hist.append(cur_i)
        i_arr = np.asarray(self._i_hist, dtype=np.float64)
        i_mean = float(np.mean(i_arr))
        i_std = float(np.std(i_arr, ddof=1)) if len(i_arr) >= 2 else 0.0
        di_dt = 0.0 if (self._prev_current is None or dt <= 1e-6) else (cur_i - self._prev_current) / dt
        self._prev_current = cur_i

        # Update lagged R0 estimator AFTER constructing this step's feature ratio
        if measured_voltage_V is not None:
            self._update_r0_from_measurement(cur_i, float(measured_voltage_V))

        cap = max(float(self.norm["initial_capacity_ah"]), 1e-6)
        v_span = max(float(self.norm["v_span"]), 1e-6)
        t_span = max(float(self.norm["temp_span"]), 1e-6)
        amb_ref = float(self.norm["ambient_temp_c"])
        v_cut = float(self.norm["v_cutoff"])
        fs = max(float(self.norm["sample_rate_hz"]), 1e-6)
        cyc_ref = max(float(self.norm["reference_cycle_life"]), 1.0)

        feat_map = {
            "i_norm": cur_i / cap,
            "dt_norm": float(np.clip(dt * fs, 0.0, 10.0)),
            "power_norm": cur_i / cap,
            "i_mean_5s_norm": i_mean / cap,
            "i_std_5s_norm": i_std / cap,
            "di_dt_norm": float(np.clip(di_dt / cap, -5.0, 5.0)),
            "ambient_temp_norm": (amb - amb_ref) / t_span,
            "aux_load_active": float(int(aux_load_active)),
            "enclosure_sealed": float(1 if self.enclosure_sealed else 0),
            "cycle_count_norm": float(np.clip(self._cycle_count / cyc_ref, 0.0, 3.0)),
            "r0_ratio_est": r0_ratio_feat,
            "ecm_soc": float(np.clip(self._soc, 0.0, 1.0)),
            "ecm_v_oc_norm": (ecm_voc - v_cut) / v_span,
            "ecm_v_rc1_norm": self._v_rc1 / v_span,
            "ecm_voltage_norm": (ecm_voltage - v_cut) / v_span,
            "ecm_temp_norm": (self._temp_c - amb_ref) / t_span,
            "ecm_ah_norm": float(np.clip(self._ah_discharged / cap, 0.0, 1.5)),
        }
        feat_vec = np.asarray([feat_map[col] for col in self.feature_columns], dtype=np.float32)

        # Pad ring buffer by repeating first observation (matches training window builder)
        if not self._feat_buf:
            for _ in range(self.window_len):
                self._feat_buf.append(feat_vec.copy())
        else:
            self._feat_buf.append(feat_vec)

        window = np.stack(list(self._feat_buf), axis=0)[np.newaxis, :, :]  # [1, T, F]

        # 3) Run ONNX residual model
        pred = self.session.run(None, {self.input_name: window})[0][0]
        v_pred = float(ecm_voltage + pred[0] * v_span)
        soc_pred = float(np.clip(self._soc + pred[1], 0.0, 1.0))
        t_pred = float(self._temp_c + pred[2] * t_span)
        soh_pred = float(np.clip(pred[3], 0.0, 1.0))

        # 4) Estimate remaining runtime [s] using smoothed discharge current
        if cur_i > 0.01:
            self._avg_discharge_a = 0.95 * self._avg_discharge_a + 0.05 * cur_i
        eff_i = max(self._avg_discharge_a, 1e-3)
        remaining_ah = soc_pred * self.ecm.initial_capacity_ah * soh_pred
        remaining_time_s = float(max(0.0, (remaining_ah / eff_i) * 3600.0))

        v_cutoff = float(self.cfg["battery"]["v_cutoff"])
        max_temp = float(self.cfg["battery"]["max_temp_c"])
        soh_warn_th = float(self.cfg["battery"]["soh_warning_threshold"])

        cutoff_warning = bool(v_pred <= v_cutoff or soc_pred <= 0.05)
        health_warning = bool(soh_pred < soh_warn_th or t_pred >= max_temp)

        return {
            "voltage_V": v_pred,
            "current_A": cur_i,
            "soc": soc_pred,
            "temp_C": t_pred,
            "soh": soh_pred,
            "remaining_time_s": remaining_time_s,
            "cutoff_warning": cutoff_warning,
            "health_warning": health_warning,
        }
