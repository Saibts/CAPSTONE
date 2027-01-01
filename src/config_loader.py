"""Load and validate config/battery_config.yaml (single source of truth)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "battery_config.yaml"

CANONICAL_REQUIRED_COLUMNS = (
    "run_id",
    "timestamp_s",
    "voltage_V",
    "current_A",
    "temp_C",
)

CANONICAL_OPTIONAL_COLUMNS = (
    "cycle_count",
    "load_level",
    "aux_load_active",
)

VALID_PROFILE_TYPES = {
    "rest_ocv",
    "steady_run",
    "dynamic_mission",
    "sealed_thermal",
}


class ConfigValidationError(ValueError):
    """Raised when battery_config.yaml is missing required fields or has invalid values."""


def _require_section(cfg: Dict[str, Any], section: str) -> Dict[str, Any]:
    if section not in cfg or not isinstance(cfg[section], dict):
        raise ConfigValidationError(f"Missing required config section: '{section}'")
    return cfg[section]


def _require_key(mapping: Dict[str, Any], section: str, key: str) -> Any:
    if key not in mapping:
        raise ConfigValidationError(f"Missing required key '{section}.{key}'")
    return mapping[key]


def _require_positive(mapping: Dict[str, Any], section: str, key: str) -> float:
    val = _require_key(mapping, section, key)
    if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
        raise ConfigValidationError(f"'{section}.{key}' must be a positive number, got {val!r}")
    return float(val)


def _require_non_negative(mapping: Dict[str, Any], section: str, key: str) -> float:
    val = _require_key(mapping, section, key)
    if not isinstance(val, (int, float)) or isinstance(val, bool) or val < 0:
        raise ConfigValidationError(f"'{section}.{key}' must be a non-negative number, got {val!r}")
    return float(val)


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate all required sections, types, and physical invariants."""
    if not isinstance(cfg, dict):
        raise ConfigValidationError("Config root must be a YAML mapping.")

    battery = _require_section(cfg, "battery")
    thermal = _require_section(cfg, "thermal")
    logging_cfg = _require_section(cfg, "logging")
    training = _require_section(cfg, "training")
    targets = _require_section(cfg, "targets")

    # Battery checks
    for key in ("name", "chemistry"):
        val = _require_key(battery, "battery", key)
        if not isinstance(val, str) or not val.strip():
            raise ConfigValidationError(f"'battery.{key}' must be a non-empty string.")

    v_full = _require_positive(battery, "battery", "v_full")
    v_nominal = _require_positive(battery, "battery", "v_nominal")
    v_cutoff = _require_positive(battery, "battery", "v_cutoff")
    if not (v_cutoff < v_nominal <= v_full):
        raise ConfigValidationError(
            f"Expected v_cutoff < v_nominal <= v_full, got "
            f"v_cutoff={v_cutoff}, v_nominal={v_nominal}, v_full={v_full}."
        )

    _require_positive(battery, "battery", "initial_capacity_ah")
    ce = float(_require_key(battery, "battery", "coulombic_efficiency"))
    if not (0.0 < ce <= 1.0):
        raise ConfigValidationError(
            f"'battery.coulombic_efficiency' must be in (0, 1], got {ce!r}."
        )

    max_temp = float(_require_key(battery, "battery", "max_temp_c"))
    ambient_temp = float(_require_key(thermal, "thermal", "ambient_temp_c"))
    if max_temp <= ambient_temp:
        raise ConfigValidationError(
            f"'battery.max_temp_c' ({max_temp}) must exceed 'thermal.ambient_temp_c' ({ambient_temp})."
        )

    soh_warn = float(_require_key(battery, "battery", "soh_warning_threshold"))
    if not (0.0 < soh_warn < 1.0):
        raise ConfigValidationError(
            f"'battery.soh_warning_threshold' must be in (0, 1), got {soh_warn!r}."
        )

    # Thermal checks
    _require_positive(thermal, "thermal", "thermal_resistance_k_per_w")
    _require_positive(thermal, "thermal", "thermal_capacitance_j_per_k")
    enclosure_sealed = _require_key(thermal, "thermal", "enclosure_sealed")
    if not isinstance(enclosure_sealed, bool):
        raise ConfigValidationError("'thermal.enclosure_sealed' must be a boolean.")

    # Logging checks
    _require_positive(logging_cfg, "logging", "sample_rate_hz")
    _require_positive(logging_cfg, "logging", "window_seconds")
    col_map = _require_key(logging_cfg, "logging", "column_mapping")
    if not isinstance(col_map, dict):
        raise ConfigValidationError("'logging.column_mapping' must be a mapping.")
    for col in CANONICAL_REQUIRED_COLUMNS:
        if col not in col_map or not isinstance(col_map[col], str) or not col_map[col].strip():
            raise ConfigValidationError(
                f"'logging.column_mapping' missing non-empty mapping for required column '{col}'."
            )

    sign = logging_cfg.get("current_discharge_sign", 1)
    if sign not in (1, -1):
        raise ConfigValidationError(
            f"'logging.current_discharge_sign' must be 1 or -1, got {sign!r}."
        )

    # Training checks
    for key in ("random_seed", "batch_size", "epochs"):
        val = _require_key(training, "training", key)
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise ConfigValidationError(f"'training.{key}' must be a non-negative integer.")
    if training["batch_size"] < 1 or training["epochs"] < 1:
        raise ConfigValidationError("'training.batch_size' and 'training.epochs' must be >= 1.")
    _require_positive(training, "training", "learning_rate")

    val_ids = _require_key(training, "training", "val_run_ids")
    test_ids = _require_key(training, "training", "test_run_ids")
    if not isinstance(val_ids, list) or not isinstance(test_ids, list):
        raise ConfigValidationError("'training.val_run_ids' and 'training.test_run_ids' must be lists.")
    overlap = set(val_ids).intersection(set(test_ids))
    if overlap:
        raise ConfigValidationError(
            f"Run IDs appear in both val_run_ids and test_run_ids: {sorted(overlap)}"
        )

    # Targets checks
    for key in ("max_voltage_rmse_v", "max_soc_mae", "max_temp_rmse_c", "max_soh_mae"):
        _require_non_negative(targets, "targets", key)

    # Optional simulation validation if present
    if "simulation" in cfg and isinstance(cfg["simulation"], dict):
        runs = cfg["simulation"].get("runs", [])
        if isinstance(runs, list):
            seen_ids = set()
            for r in runs:
                rid = r.get("id")
                if not rid or rid in seen_ids:
                    raise ConfigValidationError(f"Invalid or duplicate simulation run id: {rid!r}")
                seen_ids.add(rid)
                prof = r.get("profile")
                if prof not in VALID_PROFILE_TYPES:
                    raise ConfigValidationError(
                        f"Invalid profile '{prof}' in simulation run '{rid}'. "
                        f"Valid: {sorted(VALID_PROFILE_TYPES)}"
                    )
                soh = r.get("soh")
                if not isinstance(soh, (int, float)) or not (0.2 <= float(soh) <= 1.05):
                    raise ConfigValidationError(
                        f"Invalid soh {soh!r} in simulation run '{rid}'."
                    )

    return cfg


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML config file from disk and validate it."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return validate_config(raw)


def get_voltage_span(cfg: Dict[str, Any]) -> float:
    """Return usable voltage range (v_full - v_cutoff)."""
    b = cfg["battery"]
    return float(b["v_full"]) - float(b["v_cutoff"])


def get_temp_span(cfg: Dict[str, Any]) -> float:
    """Return temperature normalization span (max_temp_c - ambient_temp_c)."""
    return max(float(cfg["battery"]["max_temp_c"]) - float(cfg["thermal"]["ambient_temp_c"]), 1.0)


def get_window_length(cfg: Dict[str, Any]) -> int:
    """Return sliding window length in samples."""
    log_cfg = cfg["logging"]
    return max(2, int(round(float(log_cfg["window_seconds"]) * float(log_cfg["sample_rate_hz"]))))


def get_reference_resistance_ohm(cfg: Dict[str, Any], kind: str = "r0") -> float:
    """Compute generic pack resistance scale from nominal voltage, capacity, and config fraction."""
    b = cfg["battery"]
    ecm = cfg.get("ecm", {})
    base_ohm = float(b["v_nominal"]) / float(b["initial_capacity_ah"])
    if kind == "r0":
        return float(ecm.get("reference_r0_fraction", 0.015)) * base_ohm
    if kind == "r1":
        return float(ecm.get("reference_r1_fraction", 0.010)) * base_ohm
    raise ValueError(f"Unknown resistance kind: {kind!r}")


def get_project_root() -> Path:
    """Return repository root directory."""
    return Path(__file__).resolve().parent.parent
