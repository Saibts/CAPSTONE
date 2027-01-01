"""Generic config-driven synthetic battery data generator.

Generates full discharge runs (from v_full down to v_cutoff) covering all
4 required profile types (rest_ocv, steady_run, dynamic_mission, sealed_thermal)
and multiple aging levels (SoH) with mild unmodeled nonlinearities so the ML
models learn genuine physics residuals rather than trivial noise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config_loader import get_project_root, load_config
from src.ecm_model import build_default_ecm_params, effective_resistances, generic_ocv_curve


def _generate_current_profile(
    profile: str,
    load_level: str,
    rng: np.random.Generator,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (current_A, aux_load_active) schedule scaled by initial_capacity_ah."""
    sim_cfg = cfg["simulation"]
    cap_ah = float(cfg["battery"]["initial_capacity_ah"])
    fs = float(cfg["logging"]["sample_rate_hz"])
    dt = 1.0 / fs
    max_steps = int(round(float(sim_cfg.get("max_run_seconds", 24000)) * fs))

    c_low = float(sim_cfg.get("low_load_c_rate", 0.35))
    c_med = float(sim_cfg.get("med_load_c_rate", 0.65))
    c_high = float(sim_cfg.get("high_load_c_rate", 1.05))
    c_aux = float(sim_cfg.get("aux_load_c_rate", 0.12))

    current = np.zeros(max_steps, dtype=np.float64)
    aux = np.zeros(max_steps, dtype=np.int64)

    if profile == "rest_ocv":
        pulse_n = max(1, int(round(float(sim_cfg.get("rest_pulse_duration_s", 180)) * fs)))
        rest_n = max(1, int(round(float(sim_cfg.get("rest_interval_duration_s", 120)) * fs)))
        period = pulse_n + rest_n
        pulse_i = c_med * cap_ah
        for idx in range(max_steps):
            if (idx % period) < pulse_n:
                current[idx] = pulse_i
                aux[idx] = 0
            else:
                current[idx] = 0.0
                aux[idx] = 0

    elif profile == "steady_run":
        level_map = {"low": c_low, "medium": c_med, "high": c_high}
        c_rate = level_map.get(load_level, c_med)
        current[:] = c_rate * cap_ah
        # Small occasional auxiliary pulse so aux_load_active varies slightly
        aux_period = max(10, int(round(240 * fs)))
        aux_width = max(2, int(round(20 * fs)))
        for start in range(aux_period // 2, max_steps, aux_period):
            end = min(max_steps, start + aux_width)
            aux[start:end] = 1
            current[start:end] += 0.5 * c_aux * cap_ah

    elif profile in ("dynamic_mission", "sealed_thermal"):
        # Randomized step changes mimicking variable propulsion + auxiliary loads
        choices = np.array([0.05, c_low, c_med, c_high, c_high * 1.15], dtype=np.float64)
        probs = np.array([0.08, 0.25, 0.32, 0.25, 0.10], dtype=np.float64)
        t_idx = 0
        while t_idx < max_steps:
            seg_s = int(rng.integers(25, 160))
            seg_n = max(1, int(round(seg_s * fs)))
            end_idx = min(max_steps, t_idx + seg_n)
            base_c = float(rng.choice(choices, p=probs))
            aux_on = int(rng.random() < 0.35)
            total_c = base_c + (c_aux if aux_on else 0.0)
            # Add tiny continuous propulsion ripple
            ripple = rng.normal(0.0, 0.02 * cap_ah, size=end_idx - t_idx)
            current[t_idx:end_idx] = np.clip(total_c * cap_ah + ripple, 0.0, 2.0 * cap_ah)
            aux[t_idx:end_idx] = aux_on
            t_idx = end_idx
    else:
        raise ValueError(f"Unsupported profile type: {profile!r}")

    return current, aux


def simulate_single_run(
    run_spec: Dict[str, Any],
    cfg: Dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Simulate one full discharge run from v_full to v_cutoff."""
    rng = np.random.default_rng(seed)
    params = build_default_ecm_params(cfg)
    sim_cfg = cfg["simulation"]
    b = cfg["battery"]
    th = cfg["thermal"]

    fs = float(cfg["logging"]["sample_rate_hz"])
    dt = 1.0 / fs
    v_full = float(b["v_full"])
    v_cutoff = float(b["v_cutoff"])
    v_span = v_full - v_cutoff
    cap_ah = float(b["initial_capacity_ah"])

    soh = float(run_spec["soh"])
    profile = str(run_spec["profile"])
    sealed = bool(run_spec.get("sealed", profile == "sealed_thermal"))
    cycle_count = int(run_spec.get("cycle_count", 0))
    load_level = str(run_spec.get("load_level", "mixed"))
    run_id = str(run_spec["id"])

    amb_jitter = float(sim_cfg.get("ambient_jitter_c", 1.5))
    ambient_temp_c = float(th["ambient_temp_c"]) + float(rng.uniform(-amb_jitter, amb_jitter))

    current_sched, aux_sched = _generate_current_profile(profile, load_level, rng, cfg)

    q_actual_c = cap_ah * soh * 3600.0
    r_th = params.thermal_resistance_k_per_w * (params.sealed_resistance_multiplier if sealed else 1.0)
    c_th = params.thermal_capacitance_j_per_k
    tau_base = max(params.r1_new_ohm * params.c1_f, 1e-3)

    knee_frac = float(sim_cfg.get("nonideal_low_soc_knee_frac", 0.025))
    heat_frac = float(sim_cfg.get("nonideal_temp_heat_frac", 0.12))

    v_noise = float(sim_cfg.get("voltage_noise_std_frac", 0.0006)) * v_span
    i_noise = float(sim_cfg.get("current_noise_std_c_rate", 0.005)) * cap_ah
    t_noise = float(sim_cfg.get("temp_noise_std_c", 0.08))

    rows_t: List[float] = []
    rows_v: List[float] = []
    rows_i: List[float] = []
    rows_temp: List[float] = []
    rows_aux: List[int] = []

    soc = 1.0
    v_rc1 = 0.0
    temp_c = ambient_temp_c

    for idx in range(len(current_sched)):
        cur_i = float(current_sched[idx])
        t_s = idx * dt

        r0, r1 = effective_resistances(params, temp_c, soh)
        c1 = tau_base / max(float(r1), 1e-6)

        if idx > 0:
            dq = cur_i * dt / params.coulombic_efficiency
            soc = float(np.clip(soc - dq / max(q_actual_c, 1e-6), 0.0, 1.0))

            exp_term = np.exp(-dt / max(r1 * c1, 1e-6))
            v_rc1 = v_rc1 * exp_term + float(r1) * cur_i * (1.0 - exp_term)

            # Lumped thermal RC + mild unmodeled high-rate/aging excess heat
            q_joule = (cur_i ** 2) * float(r0) + (v_rc1 ** 2) / max(float(r1), 1e-6)
            aging_heat = 1.0 + heat_frac * (1.0 - soh) * 5.0 * (cur_i / max(cap_ah, 1e-6))
            q_loss = (temp_c - ambient_temp_c) / max(r_th, 1e-6)
            temp_c = temp_c + (q_joule * aging_heat - q_loss) * (dt / c_th)

        voc = float(generic_ocv_curve(soc, v_cutoff, v_full))
        # Mild unmodeled nonlinear voltage sag near low SoC under load
        low_soc_knee = knee_frac * v_span * np.exp(-soc / 0.06) * (cur_i / max(cap_ah, 1e-6))
        v_true = voc - cur_i * float(r0) - v_rc1 - low_soc_knee

        # Record with sensor noise
        v_meas = float(v_true + rng.normal(0.0, v_noise))
        i_meas = float(max(0.0, cur_i + rng.normal(0.0, i_noise)))
        t_meas = float(temp_c + rng.normal(0.0, t_noise))

        rows_t.append(t_s)
        rows_v.append(v_meas)
        rows_i.append(i_meas)
        rows_temp.append(t_meas)
        rows_aux.append(int(aux_sched[idx]))

        # Stop when reaching cutoff voltage (while discharging) or empty SoC
        if idx > 10 and ((v_true <= v_cutoff and cur_i > 0.0) or soc <= 0.002):
            break

    return pd.DataFrame(
        {
            "run_id": run_id,
            "timestamp_s": np.asarray(rows_t, dtype=np.float64),
            "voltage_V": np.asarray(rows_v, dtype=np.float64),
            "current_A": np.asarray(rows_i, dtype=np.float64),
            "temp_C": np.asarray(rows_temp, dtype=np.float64),
            "cycle_count": cycle_count,
            "load_level": load_level,
            "aux_load_active": np.asarray(rows_aux, dtype=np.int64),
        }
    )


def generate_all_synthetic_runs(
    config_path: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> List[Path]:
    """Generate all configured synthetic CSV runs into data/raw/."""
    cfg = load_config(config_path)
    root = get_project_root()
    out_dir = Path(output_dir) if output_dir is not None else (root / "data" / "raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg["training"]["random_seed"])
    runs = cfg.get("simulation", {}).get("runs", [])
    if not runs:
        raise ValueError("No runs configured under 'simulation.runs' in battery_config.yaml.")

    written: List[Path] = []
    for idx, run_spec in enumerate(runs):
        df = simulate_single_run(run_spec, cfg, seed=base_seed + idx * 101)
        out_path = out_dir / f"{run_spec['id']}.csv"
        df.to_csv(out_path, index=False)
        written.append(out_path)
        q_ah = float(np.sum(np.diff(df["timestamp_s"], prepend=0.0) * df["current_A"]) / 3600.0)
        print(
            f"[SYNTH] {out_path.name:28s} | profile={run_spec['profile']:15s} "
            f"| SoH={run_spec['soh']:.2f} | rows={len(df):5d} "
            f"| Q={q_ah:.2f} Ah | T_max={df['temp_C'].max():.1f} C"
        )

    return written


if __name__ == "__main__":
    generate_all_synthetic_runs()
