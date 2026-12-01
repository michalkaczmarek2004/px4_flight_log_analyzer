"""Validated, partial YAML overrides for analysis thresholds."""

import copy
from pathlib import Path

import numpy as np
import yaml

DEFAULT_THRESHOLDS: dict = {
    "expected_ranges": {
        "tolerance_fraction": 0.15,
        "normal_percentiles": [2.5, 97.5],
        "min_duration_s": 1.0,
        "smoothing_window_s": 0.3,
        "min_samples": 3,
    },
    "general": {"max_events_per_detector": 50, "evaluate_in_flight_only": True},
    "sampling_gaps": {
        "topics": [
            "vehicle_local_position",
            "vehicle_attitude",
            "battery_status",
            "vehicle_status",
            "sensor_combined",
            "estimator_status",
        ],
        "gap_factor": 10,
        "min_gap_s": 0.5,
        "critical_gap_s": 2.0,
    },
    "invalid_telemetry": {"critical_fraction": 0.10},
    "logging_dropouts": {"warning_duration_s": 0.2, "total_warning_s": 1.0},
    "battery": {
        "low_cell_voltage_warning_v": 3.3,
        "low_cell_voltage_critical_v": 3.0,
        "low_cell_voltage_min_duration_s": 2.0,
        "sudden_drop_per_cell_v": 0.3,
        "sudden_drop_window_s": 2.0,
        "smoothing_window_s": 0.5,
        "plausible_cell_voltage_v": [2.5, 4.5],
    },
    "altitude_tracking": {"warning_error_m": 1.0, "critical_error_m": 3.0, "min_duration_s": 2.0},
    "position_tracking": {"warning_error_m": 2.0, "critical_error_m": 5.0, "min_duration_s": 2.0},
    "estimator_resets": {
        "xy_jump_warning_m": 1.0,
        "z_jump_warning_m": 0.5,
        "vxy_jump_warning_ms": 1.0,
        "vz_jump_warning_ms": 0.5,
        "heading_jump_warning_deg": 10.0,
    },
    "estimator_quality": {
        "eph_warning_m": 5.0,
        "epv_warning_m": 10.0,
        "test_ratio_warning": 1.0,
        "min_duration_s": 2.0,
    },
    "flight_events": {
        "report_mode_changes": True,
        "message_levels": ["WARNING", "ERROR", "CRITICAL", "ALERT", "EMERGENCY"],
    },
    "gps_quality": {"min_satellites": 6, "eph_warning_m": 5.0, "min_duration_s": 1.0},
    "imu_health": {"accel_vibration_warning_ms2": 4.9, "min_duration_s": 1.0},
    "control_allocation": {"min_duration_s": 1.0},
    "link_loss": {"min_duration_s": 1.0},
    "log_ending": {"max_state_age_s": 2.0},
    "rate_tracking": {"warning_error_deg_s": 30.0, "critical_error_deg_s": 90.0, "min_duration_s": 1.0},
}


def _merge(defaults: dict, override: dict) -> dict:
    merged = copy.deepcopy(defaults)
    for key, value in (override or {}).items():
        if key not in defaults:
            raise ValueError(f"Unknown threshold key: {key}")
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_thresholds(path: str | Path | None) -> dict:
    """Thresholds from a YAML file merged over DEFAULT_THRESHOLDS (missing keys keep defaults)."""
    if path is None:
        return copy.deepcopy(DEFAULT_THRESHOLDS)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Threshold config not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    merged = _merge(DEFAULT_THRESHOLDS, data)
    validate_thresholds(merged)
    return merged


def validate_thresholds(config: dict) -> None:
    """Reject typos, YAML booleans used as numbers, non-finite and inverted thresholds."""
    for section, defaults in DEFAULT_THRESHOLDS.items():
        values = config[section]
        if not isinstance(values, dict):
            raise ValueError(f"{section}: expected a mapping")
        for key, default in defaults.items():
            value = values[key]
            label = f"{section}.{key}"
            if isinstance(default, bool):
                valid = isinstance(value, bool)
            elif isinstance(default, list):
                valid = isinstance(value, list) and bool(value)
                if valid and isinstance(default[0], str):
                    valid = all(isinstance(v, str) and v for v in value)
                elif valid:
                    valid = (
                        len(value) == 2
                        and all(type(v) in (int, float) and np.isfinite(v) for v in value)
                        and 0 < value[0] < value[1]
                    )
            else:
                valid = type(value) in (int, float) and np.isfinite(value) and value > 0
                if isinstance(default, int):
                    valid = valid and type(value) is int
            if not valid:
                raise ValueError(f"{label}: invalid value {value!r}")
    if config["invalid_telemetry"]["critical_fraction"] > 1:
        raise ValueError("invalid_telemetry.critical_fraction must be <= 1")
    if config["expected_ranges"]["tolerance_fraction"] > 1:
        raise ValueError("expected_ranges.tolerance_fraction must be <= 1")
    if config["expected_ranges"]["normal_percentiles"][1] > 100:
        raise ValueError("expected_ranges.normal_percentiles must be within (0, 100]")
    for section, warning, critical in (
        ("altitude_tracking", "warning_error_m", "critical_error_m"),
        ("position_tracking", "warning_error_m", "critical_error_m"),
        ("rate_tracking", "warning_error_deg_s", "critical_error_deg_s"),
        ("sampling_gaps", "min_gap_s", "critical_gap_s"),
        ("battery", "low_cell_voltage_critical_v", "low_cell_voltage_warning_v"),
    ):
        if config[section][warning] > config[section][critical]:
            raise ValueError(f"{section}.{warning} must be <= {critical}")
    if not set(config["flight_events"]["message_levels"]) <= {
        "WARNING",
        "ERROR",
        "CRITICAL",
        "ALERT",
        "EMERGENCY",
        "INFO",
        "DEBUG",
    }:
        raise ValueError("flight_events.message_levels contains an unknown log level")
