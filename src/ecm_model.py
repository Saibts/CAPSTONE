"""Generic 1RC Thevenin Equivalent Circuit Model + first-order thermal RC model.

Completely hardware-agnostic: all nominal scales, polynomial degree, thermal
constants, and aging sensitivities come from config/battery_config.yaml.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.config_loader import get_reference_resistance_ohm


@dataclass
class ECMParameters:
    """Serializable parameters for a temperature- and aging-dependent 1RC ECM."""

    v_full: float
    v_nominal: float
    v_cutoff: float
    initial_capacity_ah: float
    coulombic_efficiency: float
    ocv_poly_coeffs: List[float]          # numpy polyval order (highest degree first)
    r0_new_ohm: float
    r1_new_ohm: float
    c1_f: float
    temp_ref_c: float
    temp_coeff_r: float
    r0_aging_slope: float
    r1_aging_slope: float
    thermal_resistance_k_per_w: float
    thermal_capacitance_j_per_k: float
    sealed_resistance_multiplier: float
    entropic_coeff_v_per_k: float = 0.0
    fit_voltage_rmse_v: float = 0.0
    fit_temp_rmse_c: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ECMParameters":
        return cls(**data)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ECMParameters":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def generic_ocv_curve(soc: np.ndarray | float, v_cutoff: float, v_full: float) -> np.ndarray | float:
    """Generic smooth monotonic normalized Li-ion-like OCV(SoC) shape scaled to [v_cutoff, v_full].

    Used as the default prior for synthetic data generation and fallback initialization.
    Actual OCV coefficients are re-fitted from data in fit_ecm_from_runs().
    """
    s = np.clip(soc, 0.0, 1.0)
    # Smooth curve capturing steep knee below ~15% SoC, flat mid-band, mild rise near 100%
    raw = (
        0.58 * s
        + 0.24 * (1.0 - np.exp(-s / 0.08))
        + 0.14 * np.power(s, 3.0)
        + 0.04 * np.power(s, 8.0)
    )
    raw_0 = 0.0
    raw_1 = 0.58 + 0.24 * (1.0 - np.exp(-1.0 / 0.08)) + 0.14 + 0.04
    norm = (raw - raw_0) / (raw_1 - raw_0)
    return v_cutoff + norm * (v_full - v_cutoff)


def build_default_ecm_params(cfg: Dict[str, Any]) -> ECMParameters:
    """Construct baseline ECMParameters directly from battery_config.yaml."""
    b = cfg["battery"]
    th = cfg["thermal"]
    ecm = cfg.get("ecm", {})

    r0 = get_reference_resistance_ohm(cfg, "r0")
    r1 = get_reference_resistance_ohm(cfg, "r1")
    tau1 = float(ecm.get("reference_tau1_s", 28.0))
    c1 = max(tau1 / max(r1, 1e-6), 1.0)

    deg = int(ecm.get("ocv_poly_degree", 5))
    soc_grid = np.linspace(0.0, 1.0, 200)
    ocv_grid = generic_ocv_curve(soc_grid, float(b["v_cutoff"]), float(b["v_full"]))
    coeffs = np.polyfit(soc_grid, ocv_grid, deg=deg).tolist()

    return ECMParameters(
        v_full=float(b["v_full"]),
        v_nominal=float(b["v_nominal"]),
        v_cutoff=float(b["v_cutoff"]),
        initial_capacity_ah=float(b["initial_capacity_ah"]),
        coulombic_efficiency=float(b["coulombic_efficiency"]),
        ocv_poly_coeffs=coeffs,
        r0_new_ohm=r0,
        r1_new_ohm=r1,
        c1_f=c1,
        temp_ref_c=float(th["ambient_temp_c"]),
        temp_coeff_r=float(ecm.get("reference_temp_coeff_r", 0.018)),
        r0_aging_slope=float(ecm.get("r0_aging_growth_per_soh_loss", 2.5)),
        r1_aging_slope=float(ecm.get("r1_aging_growth_per_soh_loss", 1.5)),
        thermal_resistance_k_per_w=float(th["thermal_resistance_k_per_w"]),
        thermal_capacitance_j_per_k=float(th["thermal_capacitance_j_per_k"]),
        sealed_resistance_multiplier=float(th.get("sealed_resistance_multiplier", 2.2)),
        entropic_coeff_v_per_k=float(ecm.get("entropic_coeff_v_per_k", 0.0)),
    )


def eval_ocv(params: ECMParameters, soc: np.ndarray | float) -> np.ndarray | float:
    """Evaluate fitted polynomial OCV(SoC), clipped to sane bounds around [v_cutoff, v_full]."""
    s = np.clip(soc, 0.0, 1.0)
    v = np.polyval(np.asarray(params.ocv_poly_coeffs, dtype=np.float64), s)
    margin = 0.05 * (params.v_full - params.v_cutoff)
    return np.clip(v, params.v_cutoff - margin, params.v_full + margin)


def effective_resistances(
    params: ECMParameters,
    temp_c: float | np.ndarray,
    soh: float | np.ndarray = 1.0,
) -> Tuple[float | np.ndarray, float | np.ndarray]:
    """Compute temperature- and aging-adjusted (R0, R1)."""
    soh_loss = np.clip(1.0 - soh, 0.0, 0.7)
    temp_factor = np.exp(params.temp_coeff_r * np.clip(params.temp_ref_c - temp_c, -40.0, 50.0))
    r0 = params.r0_new_ohm * temp_factor * (1.0 + params.r0_aging_slope * soh_loss)
    r1 = params.r1_new_ohm * temp_factor * (1.0 + params.r1_aging_slope * soh_loss)
    return r0, r1


def simulate_ecm_run(
    params: ECMParameters,
    current_a: np.ndarray,
    dt_s: np.ndarray,
    ambient_temp_c: np.ndarray | float,
    soh: float = 1.0,
    enclosure_sealed: bool = False,
    soc_init: float = 1.0,
    temp_init_c: Optional[float] = None,
    use_nominal_capacity: bool = False,
) -> Dict[str, np.ndarray]:
    """Simulate a 1RC Thevenin + first-order thermal RC run forward in time.

    When `use_nominal_capacity=True`, the model uses `initial_capacity_ah` and
    fresh resistance (`soh=1.0`), which matches zero-leakage open-loop ECM rollout
    for ML residual learning.
    """
    n = len(current_a)
    amb_arr = (
        np.full(n, float(ambient_temp_c), dtype=np.float64)
        if np.ndim(ambient_temp_c) == 0
        else np.asarray(ambient_temp_c, dtype=np.float64)
    )

    eff_soh = 1.0 if use_nominal_capacity else float(np.clip(soh, 0.2, 1.05))
    cap_ah = params.initial_capacity_ah if use_nominal_capacity else params.initial_capacity_ah * eff_soh
    cap_coulombs = max(cap_ah * 3600.0, 1e-6)
    r_th = params.thermal_resistance_k_per_w * (
        params.sealed_resistance_multiplier if enclosure_sealed else 1.0
    )
    c_th = max(params.thermal_capacitance_j_per_k, 1.0)
    tau_base = max(params.r1_new_ohm * params.c1_f, 1e-3)

    soc = np.empty(n, dtype=np.float64)
    v_oc = np.empty(n, dtype=np.float64)
    v_rc1 = np.empty(n, dtype=np.float64)
    voltage = np.empty(n, dtype=np.float64)
    temp = np.empty(n, dtype=np.float64)
    r0_arr = np.empty(n, dtype=np.float64)
    ah_used = np.empty(n, dtype=np.float64)

    s_cur = float(np.clip(soc_init, 0.0, 1.0))
    v1_cur = 0.0
    t_cur = float(amb_arr[0] if temp_init_c is None else temp_init_c)
    used_cur = 0.0

    for i in range(n):
        cur_i = float(current_a[i])
        dt = float(dt_s[i]) if i > 0 else 0.0
        amb = float(amb_arr[i])

        r0, r1 = effective_resistances(params, t_cur, eff_soh)
        c1 = tau_base / max(float(r1), 1e-6)

        if dt > 0.0:
            # Coulomb counting (positive current = discharge)
            dq = cur_i * dt / params.coulombic_efficiency if cur_i >= 0.0 else cur_i * dt * params.coulombic_efficiency
            s_cur = float(np.clip(s_cur - dq / cap_coulombs, 0.0, 1.0))
            used_cur += max(cur_i, 0.0) * dt / 3600.0

            # Exact exponential update for 1RC polarization branch
            exp_term = np.exp(-dt / max(r1 * c1, 1e-6))
            v1_cur = v1_cur * exp_term + r1 * cur_i * (1.0 - exp_term)

            # First-order lumped thermal model: Joule + polarization + optional entropic heat
            t_kelvin = t_cur + 273.15
            q_gen = (cur_i ** 2) * r0 + (v1_cur ** 2) / max(r1, 1e-6) + cur_i * t_kelvin * params.entropic_coeff_v_per_k
            q_loss = (t_cur - amb) / max(r_th, 1e-6)
            t_cur = t_cur + (q_gen - q_loss) * (dt / c_th)

        voc_i = float(eval_ocv(params, s_cur))
        v_term = voc_i - cur_i * float(r0) - v1_cur

        soc[i] = s_cur
        v_oc[i] = voc_i
        v_rc1[i] = v1_cur
        voltage[i] = v_term
        temp[i] = t_cur
        r0_arr[i] = float(r0)
        ah_used[i] = used_cur

    return {
        "soc": soc,
        "v_oc": v_oc,
        "v_rc1": v_rc1,
        "voltage_V": voltage,
        "temp_C": temp,
        "r0_ohm": r0_arr,
        "ah_discharged": ah_used,
    }


def _bin_soc_ocv(soc_pts: np.ndarray, ocv_pts: np.ndarray) -> Tuple[List[float], List[float]]:
    bins = np.linspace(0.0, 1.0, 41)
    idx = np.clip(np.digitize(soc_pts, bins) - 1, 0, len(bins) - 2)
    b_soc, b_ocv = [], []
    for k in range(len(bins) - 1):
        mask = idx == k
        if mask.sum() >= 3:
            b_soc.append(float(np.median(soc_pts[mask])))
            b_ocv.append(float(np.median(ocv_pts[mask])))
    return b_soc, b_ocv


def fit_ocv_curve(
    train_df: pd.DataFrame,
    params: ECMParameters,
    degree: int = 5,
) -> List[float]:
    """Fit OCV(SoC) polynomial from low-current / rest samples spanning SoC.

    Real constant-current datasets (e.g. NASA PCoE) often contain rest samples
    only near SoC=1.0; when rest samples do not span at least 50% SoC range,
    fall back to IR-compensated discharge voltage across all SoC bins.
    """
    low_c_thresh = 0.08 * params.initial_capacity_ah
    rest_mask = train_df["current_A"].abs() <= low_c_thresh

    use_rest = False
    b_soc: List[float] = []
    b_ocv: List[float] = []
    if rest_mask.sum() >= max(50, degree * 10):
        sub = train_df.loc[rest_mask]
        cand_soc, cand_ocv = _bin_soc_ocv(
            sub["soc"].to_numpy(dtype=np.float64),
            sub["voltage_V"].to_numpy(dtype=np.float64),
        )
        if len(cand_soc) >= degree + 4 and (max(cand_soc) - min(cand_soc)) >= 0.5:
            b_soc, b_ocv = cand_soc, cand_ocv
            use_rest = True

    if not use_rest:
        # IR-compensated voltage across full discharge curve
        soc_pts = train_df["soc"].to_numpy(dtype=np.float64)
        r0_est = params.r0_new_ohm + 0.5 * params.r1_new_ohm
        ocv_pts = (
            train_df["voltage_V"].to_numpy(dtype=np.float64)
            + train_df["current_A"].to_numpy(dtype=np.float64) * r0_est
        )
        b_soc, b_ocv = _bin_soc_ocv(soc_pts, ocv_pts)

    if len(b_soc) < degree + 2:
        b_soc = train_df["soc"].to_numpy(dtype=np.float64).tolist()
        b_ocv = train_df["voltage_V"].to_numpy(dtype=np.float64).tolist()

    b_soc_arr = np.asarray(b_soc, dtype=np.float64)
    b_ocv_arr = np.asarray(b_ocv, dtype=np.float64)

    coeffs = np.polyfit(b_soc_arr, b_ocv_arr, deg=degree)
    return coeffs.tolist()


def _infer_run_sealed_flag(run_df: pd.DataFrame) -> bool:
    if "enclosure_sealed" in run_df.columns:
        return bool(int(run_df["enclosure_sealed"].iloc[0]) == 1)
    rid = str(run_df["run_id"].iloc[0]).lower()
    return "sealed" in rid


def fit_ecm_from_runs(
    train_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> ECMParameters:
    """Fit OCV(SoC), R0, R1, C1, aging slopes, and thermal RC parameters on TRAIN runs only."""
    params = build_default_ecm_params(cfg)
    deg = int(cfg.get("ecm", {}).get("ocv_poly_degree", 5))

    # 1) Fit OCV-SoC curve from training runs only
    params.ocv_poly_coeffs = fit_ocv_curve(train_df, params, degree=deg)

    # Prepare downsampled run arrays for fast nonlinear least squares.
    # If a real dataset contains many cycles (e.g. 100+ NASA runs), subsample
    # evenly spaced runs across the aging curve so fitting finishes in seconds.
    all_groups = list(train_df.groupby("run_id", sort=True))
    if len(all_groups) > 24:
        pick = np.linspace(0, len(all_groups) - 1, 24, dtype=int)
        selected_groups = [all_groups[i] for i in sorted(set(pick.tolist()))]
    else:
        selected_groups = all_groups

    run_groups: List[Dict[str, Any]] = []
    for rid, g in selected_groups:
        g = g.sort_values("timestamp_s")
        # Subsample only every 2..4 rows for fitting speed while preserving dynamics
        step = max(1, len(g) // 600)
        sub = g.iloc[::step].copy()
        ts = sub["timestamp_s"].to_numpy(dtype=np.float64)
        dt = np.diff(ts, prepend=ts[0])
        amb = float(sub["ambient_temp_C"].iloc[0]) if "ambient_temp_C" in sub.columns else float(sub["temp_C"].iloc[0])
        run_groups.append(
            {
                "run_id": rid,
                "current_A": sub["current_A"].to_numpy(dtype=np.float64),
                "dt_s": dt,
                "voltage_V": sub["voltage_V"].to_numpy(dtype=np.float64),
                "temp_C": sub["temp_C"].to_numpy(dtype=np.float64),
                "soc_true": sub["soc"].to_numpy(dtype=np.float64),
                "soh": float(sub["soh"].iloc[0]),
                "ambient_temp_C": amb,
                "sealed": _infer_run_sealed_flag(sub),
            }
        )

    # 2) Jointly fit electrical parameters (R0, R1, tau1, r0_aging_slope, r1_aging_slope, temp_coeff_r)
    r0_init = params.r0_new_ohm
    r1_init = params.r1_new_ohm
    tau1_init = max(r1_init * params.c1_f, 1.0)
    x0_elec = np.array([
        r0_init,
        r1_init,
        tau1_init,
        params.r0_aging_slope,
        params.r1_aging_slope,
        params.temp_coeff_r,
    ], dtype=np.float64)
    lb_elec = np.array([r0_init * 0.1, r1_init * 0.1, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ub_elec = np.array([r0_init * 10.0, r1_init * 10.0, 300.0, 10.0, 10.0, 0.08], dtype=np.float64)
    x0_elec = np.clip(x0_elec, lb_elec * 1.01, ub_elec * 0.99)

    def _elec_residuals(x: np.ndarray) -> np.ndarray:
        p = ECMParameters(**params.to_dict())
        p.r0_new_ohm = float(x[0])
        p.r1_new_ohm = float(x[1])
        p.c1_f = float(x[2]) / max(float(x[1]), 1e-6)
        p.r0_aging_slope = float(x[3])
        p.r1_aging_slope = float(x[4])
        p.temp_coeff_r = float(x[5])
        res_list: List[np.ndarray] = []
        for rg in run_groups:
            sim = simulate_ecm_run(
                p,
                rg["current_A"],
                rg["dt_s"],
                rg["ambient_temp_C"],
                soh=rg["soh"],
                enclosure_sealed=rg["sealed"],
                soc_init=float(rg["soc_true"][0]),
                temp_init_c=float(rg["temp_C"][0]),
                use_nominal_capacity=False,
            )
            res_list.append(sim["voltage_V"] - rg["voltage_V"])
        return np.concatenate(res_list)

    opt_e = least_squares(_elec_residuals, x0_elec, bounds=(lb_elec, ub_elec), max_nfev=60)
    params.r0_new_ohm = float(opt_e.x[0])
    params.r1_new_ohm = float(opt_e.x[1])
    params.c1_f = float(opt_e.x[2]) / max(float(opt_e.x[1]), 1e-6)
    params.r0_aging_slope = float(opt_e.x[3])
    params.r1_aging_slope = float(opt_e.x[4])
    params.temp_coeff_r = float(opt_e.x[5])

    # 3) Fit thermal parameters (R_th, C_th, sealed_multiplier)
    rth_init = params.thermal_resistance_k_per_w
    cth_init = params.thermal_capacitance_j_per_k
    mult_init = params.sealed_resistance_multiplier
    x0_th = np.array([rth_init, cth_init, mult_init], dtype=np.float64)
    lb_th = np.array([rth_init * 0.2, cth_init * 0.2, 1.0], dtype=np.float64)
    ub_th = np.array([rth_init * 5.0, cth_init * 5.0, 6.0], dtype=np.float64)
    x0_th = np.clip(x0_th, lb_th * 1.01, ub_th * 0.99)

    def _th_residuals(x: np.ndarray) -> np.ndarray:
        p = ECMParameters(**params.to_dict())
        p.thermal_resistance_k_per_w = float(x[0])
        p.thermal_capacitance_j_per_k = float(x[1])
        p.sealed_resistance_multiplier = float(x[2])
        res_list: List[np.ndarray] = []
        for rg in run_groups:
            sim = simulate_ecm_run(
                p,
                rg["current_A"],
                rg["dt_s"],
                rg["ambient_temp_C"],
                soh=rg["soh"],
                enclosure_sealed=rg["sealed"],
                soc_init=float(rg["soc_true"][0]),
                temp_init_c=float(rg["temp_C"][0]),
                use_nominal_capacity=False,
            )
            res_list.append(sim["temp_C"] - rg["temp_C"])
        return np.concatenate(res_list)

    opt_t = least_squares(_th_residuals, x0_th, bounds=(lb_th, ub_th), max_nfev=50)
    params.thermal_resistance_k_per_w = float(opt_t.x[0])
    params.thermal_capacitance_j_per_k = float(opt_t.x[1])
    params.sealed_resistance_multiplier = float(opt_t.x[2])

    # Compute fit quality metrics across full training runs
    v_errs, t_errs = [], []
    for rg in run_groups:
        sim = simulate_ecm_run(
            params,
            rg["current_A"],
            rg["dt_s"],
            rg["ambient_temp_C"],
            soh=rg["soh"],
            enclosure_sealed=rg["sealed"],
            soc_init=float(rg["soc_true"][0]),
            temp_init_c=float(rg["temp_C"][0]),
            use_nominal_capacity=False,
        )
        v_errs.append(sim["voltage_V"] - rg["voltage_V"])
        t_errs.append(sim["temp_C"] - rg["temp_C"])

    params.fit_voltage_rmse_v = float(np.sqrt(np.mean(np.concatenate(v_errs) ** 2)))
    params.fit_temp_rmse_c = float(np.sqrt(np.mean(np.concatenate(t_errs) ** 2)))
    return params


def add_ecm_features(df: pd.DataFrame, params: ECMParameters, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Attach strictly causal open-loop ECM rollout features to each run.

    Uses nominal `initial_capacity_ah` and fresh `R0/R1` (NO ground-truth SoH or
    Q_measured leakage!) so train, val, test, and real-time inference match identically.
    """
    out_parts: List[pd.DataFrame] = []
    amb_default = float(cfg["thermal"]["ambient_temp_c"])

    for rid, g in df.groupby("run_id", sort=False):
        g = g.sort_values("timestamp_s").copy()
        cur = g["current_A"].to_numpy(dtype=np.float64)
        dt = g["dt_s"].to_numpy(dtype=np.float64)
        amb = (
            g["ambient_temp_C"].to_numpy(dtype=np.float64)
            if "ambient_temp_C" in g.columns
            else np.full(len(g), amb_default, dtype=np.float64)
        )
        sealed = _infer_run_sealed_flag(g)

        sim = simulate_ecm_run(
            params=params,
            current_a=cur,
            dt_s=dt,
            ambient_temp_c=amb,
            soh=1.0,
            enclosure_sealed=sealed,
            soc_init=1.0,
            temp_init_c=float(amb[0]),
            use_nominal_capacity=True,
        )
        g["ecm_soc"] = sim["soc"]
        g["V_oc_est"] = sim["v_oc"]
        g["ecm_v_rc1"] = sim["v_rc1"]
        g["ecm_voltage_V"] = sim["voltage_V"]
        g["ecm_temp_C"] = sim["temp_C"]
        g["ecm_ah_discharged"] = sim["ah_discharged"]
        out_parts.append(g)

    return pd.concat(out_parts, ignore_index=True)


def run_ecm_fit_cli(config_path: Optional[str] = None) -> ECMParameters:
    """Convenience entry point to fit ECM on processed train split and save."""
    from src.config_loader import get_project_root, load_config

    cfg = load_config(config_path)
    root = get_project_root()
    proc_dir = root / "data" / "processed"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(proc_dir / "train.csv")
    params = fit_ecm_from_runs(train_df, cfg)
    params.save(models_dir / "ecm_params.json")

    # Enrich train/val/test CSVs with causal ECM baseline predictions
    for split in ("train", "val", "test"):
        split_path = proc_dir / f"{split}.csv"
        df = pd.read_csv(split_path)
        df = add_ecm_features(df, params, cfg)
        df.to_csv(split_path, index=False)

    print(
        f"[ECM] Fitted on train runs -> V_RMSE={params.fit_voltage_rmse_v:.4f} V, "
        f"T_RMSE={params.fit_temp_rmse_c:.3f} C, R0={params.r0_new_ohm:.4f} ohm, "
        f"R1={params.r1_new_ohm:.4f} ohm, C1={params.c1_f:.1f} F"
    )
    return params


if __name__ == "__main__":
    run_ecm_fit_cli()
