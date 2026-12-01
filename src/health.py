"""Additional diagnostics motivated by PX4 field reports.

Rules use documented uORB fields, not inferred hardware causes. See
docs/ANALYSIS_REVIEW.md for references, units and known limitations.
"""

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from src.detection import (
    ARMING_STATE_ARMED,
    CRITICAL,
    NOT_APPLICABLE,
    UNAVAILABLE,
    WARNING,
    Anomaly,
    DetectorResult,
    _get,
    _intervals,
    _result,
    _round,
    _state_at,
    flight_mask,
)
from src.preprocessing import align_signals
from src.telemetry import instances


@dataclass
class Rule:
    title: str
    field: str
    values: np.ndarray
    bad: np.ndarray
    threshold: float
    unit: str = ""
    severity: str = WARNING
    duration: float | None = None
    minimum: bool = False
    detail: str = ""
    critical_threshold: float | None = None


def _evaluate(name, title, topics, thresholds, sources, rules_for, notes=()):
    """Apply interval rules consistently; absent or non-finite data never passes."""
    events, limitations = [], list(notes)
    available = evaluated = False
    for key, df in sources:
        df = df.sort_values("time_s", kind="stable")
        t = df["time_s"].to_numpy(dtype=float)
        airborne, flight_notes = flight_mask(t, topics, thresholds)
        limitations.extend(flight_notes)
        for rule in rules_for(df):
            values = np.asarray(rule.values, dtype=float)
            finite = np.isfinite(values)
            available |= bool(finite.any())
            evaluated |= bool((finite & airborne).any())
            duration = thresholds.get(name, {}).get("min_duration_s", 0.0) if rule.duration is None else rule.duration
            for a, b in _intervals(t, airborne & finite & rule.bad, duration):
                worst = (np.nanmin if rule.minimum else np.nanmax)(values[a : b + 1])
                severity = (
                    CRITICAL
                    if rule.critical_threshold is not None and worst >= rule.critical_threshold
                    else rule.severity
                )
                events.append(
                    Anomaly(
                        name,
                        severity,
                        rule.title,
                        f"{key}.{rule.field}: {rule.title.lower()} for {t[b] - t[a]:.2f} s. {rule.detail}".strip(),
                        _round(t[a]),
                        _round(t[b]),
                        _round(worst),
                        rule.threshold,
                        rule.unit,
                        key,
                        {"field": rule.field},
                    )
                )
    limitations = list(dict.fromkeys(limitations))
    if not available:
        return DetectorResult(
            name, title, UNAVAILABLE, "Required fields with finite values were not logged.", notes=limitations
        )
    if not evaluated:
        return DetectorResult(
            name, title, NOT_APPLICABLE, "No usable samples in the evaluated flight phase.", notes=limitations
        )
    return _result(name, title, events, limitations, thresholds, "No threshold violations in the available fields.")


def detect_gps_quality(topics: dict, thresholds: dict) -> DetectorResult:
    cfg = thresholds["gps_quality"]
    # Inspect receivers; the selected/fused topic is a fallback, not an extra alarm source.
    sources = list(instances(topics, "sensor_gps")) or list(instances(topics, "vehicle_gps_position"))

    def rules(df):
        if "fix_type" in df:
            v = df["fix_type"].to_numpy(dtype=float)
            v = np.where(np.isin(v, [0, 1, 2, 3, 4, 5, 6, 8]), v, np.nan)
            yield Rule(
                "GNSS fix unavailable or extrapolated",
                "fix_type",
                v,
                (v < 3) | (v == 8),
                3,
                minimum=True,
                detail="Fix type 8 is extrapolated; this alone does not establish a navigation failure.",
            )
        if "satellites_used" in df:
            v = df["satellites_used"].to_numpy(dtype=float)
            v = np.where(v >= 0, v, np.nan)
            yield Rule(
                "Low GNSS satellite count",
                "satellites_used",
                v,
                v < cfg["min_satellites"],
                cfg["min_satellites"],
                minimum=True,
            )
        if "eph" in df:
            v = df["eph"].to_numpy(dtype=float)
            v = np.where(v > 0, v, np.nan)
            yield Rule("Poor GNSS horizontal accuracy", "eph", v, v > cfg["eph_warning_m"], cfg["eph_warning_m"], "m")
        for field, label in (("jamming_state", "jamming"), ("spoofing_state", "spoofing")):
            if field in df:
                v = df[field].to_numpy(dtype=float)
                v = np.where(np.isin(v, [1, 2, 3]), v, np.nan)  # 0 means UNKNOWN, not healthy
                yield Rule(
                    f"Receiver reports possible {label}",
                    field,
                    v,
                    v >= 2,
                    2,
                    duration=0.0,
                    detail="Receiver indication; interference source is not identified.",
                )

    return _evaluate(
        "gps_quality",
        "GNSS quality and interference",
        topics,
        thresholds,
        sources,
        rules,
        ["All logged receivers are inspected, including backups. Raw jamming_indicator has no universal threshold."],
    )


def detect_imu_health(topics: dict, thresholds: dict, metadata: dict | None = None) -> DetectorResult:
    version = re.match(r"v?(\d+)\.(\d+)", str((metadata or {}).get("firmware", "")))
    vibration_units_known = bool(version and (int(version[1]), int(version[2])) >= (1, 13))
    cfg = thresholds["imu_health"]

    def rules(df):
        for sensor in ("accel", "gyro"):
            for axis in range(3):
                field = f"{sensor}_clipping[{axis}]"
                if field not in df:
                    continue
                counts = df[field].to_numpy(dtype=float)
                delta = np.r_[np.nan, np.diff(counts)]
                # Baseline is historical. A decreasing counter/device change is a restart, not clipping.
                delta[delta < 0] = np.nan
                device = f"{sensor}_device_id"
                if device in df:
                    changed = np.r_[False, np.diff(df[device].to_numpy(dtype=float)) != 0]
                    delta[changed] = np.nan
                # Don't attribute counter increments across a missing interval to the current flight phase.
                t = df["time_s"].to_numpy()
                airborne, _ = flight_mask(t, topics, thresholds)
                dt = np.diff(t)
                typical = np.median(dt[dt > 0]) if (dt > 0).any() else 0
                continuous = np.r_[False, (dt > 0) & (dt <= 5 * typical)]
                delta[~continuous] = np.nan
                bad = (delta > 0) & np.r_[False, airborne[:-1]]
                yield Rule(
                    f"{sensor.capitalize()} clipping on {'XYZ'[axis]}",
                    field,
                    delta,
                    bad,
                    0,
                    "counts/sample",
                    duration=0.0,
                    detail="Counter increased since the preceding sample; inspect vibration and sensor mounting.",
                )
        field = "accel_vibration_metric"
        if vibration_units_known and field in df:
            v = df[field].to_numpy(dtype=float)
            yield Rule(
                "High accelerometer vibration",
                field,
                v,
                v > cfg["accel_vibration_warning_ms2"],
                cfg["accel_vibration_warning_ms2"],
                "m/s²",
            )

    notes = ["All logged IMUs are inspected; a backup IMU alarm does not establish failure of the selected IMU."]
    if not vibration_units_known:
        notes.append(
            "Acceleration vibration threshold skipped: firmware is unknown or older than PX4 1.13 (different units)."
        )
    return _evaluate(
        "imu_health",
        "IMU clipping and vibration",
        topics,
        thresholds,
        instances(topics, "vehicle_imu_status"),
        rules,
        notes,
    )


def detect_control_allocation(topics: dict, thresholds: dict) -> DetectorResult:
    def rules(df):
        for field, label in (("thrust_setpoint_achieved", "Thrust"), ("torque_setpoint_achieved", "Torque")):
            if field in df:
                v = df[field].to_numpy(dtype=float)
                v = np.where(np.isin(v, [0, 1]), v, np.nan)
                yield Rule(
                    f"{label} allocation not achieved",
                    field,
                    v,
                    v == 0,
                    1,
                    detail="Allocator could not allocate the requested command; this is not a measurement of actual thrust.",
                )
        field = "handled_motor_failure_mask"
        if field in df:
            v = df[field].to_numpy(dtype=float)
            yield Rule(
                "Allocator excluded failed motor(s)",
                field,
                v,
                v > 0,
                0,
                severity=CRITICAL,
                duration=0.0,
                detail="Measured value is the PX4 motor bitmask.",
            )

    return _evaluate(
        "control_allocation",
        "Control allocation",
        topics,
        thresholds,
        instances(topics, "control_allocator_status"),
        rules,
        ["Individual actuator saturation alone is not treated as failure: allocation may still succeed."],
    )


def detect_estimator_switches(topics: dict, thresholds: dict) -> DetectorResult:
    def rules(df):
        if "primary_instance" not in df:
            return
        v = df["primary_instance"].to_numpy(dtype=float)
        changed = np.r_[False, np.isfinite(v[1:]) & np.isfinite(v[:-1]) & (v[1:] != v[:-1])]
        yield Rule(
            "Active EKF instance changed",
            "primary_instance",
            v,
            changed,
            0,
            duration=0.0,
            detail="Selected estimator changed; inspect both instances and their sensors.",
        )

    return _evaluate(
        "estimator_switches",
        "EKF instance switches",
        topics,
        thresholds,
        instances(topics, "estimator_selector_status"),
        rules,
    )


def detect_link_loss(topics: dict, thresholds: dict) -> DetectorResult:
    flags = {
        "manual_control_signal_lost": "RC",
        "gcs_connection_lost": "GCS",
        "offboard_control_signal_lost": "Offboard",
        "rc_signal_lost": "RC",
        "data_link_lost": "GCS",
    }
    # New failsafe_flags takes precedence per link; older vehicle_status remains a fallback.
    seen = set()
    sources = list(instances(topics, "failsafe_flags")) + list(instances(topics, "vehicle_status"))

    def rules(df):
        for field, label in flags.items():
            if field not in df or label in seen:
                continue
            v = df[field].to_numpy(dtype=float)
            if not np.isin(v, [0, 1]).any():
                continue
            seen.add(label)
            # An unused link can be absent throughout a flight; report only loss after observed availability.
            had_link = pd.Series(v == 0).cummax().to_numpy()
            values = np.where(had_link & np.isin(v, [0, 1]), v, np.nan)
            bad = v == 1
            status = _get(topics, "vehicle_status")
            if label == "Offboard" and status is not None and "nav_state" in status:
                mode = _state_at(df["time_s"].to_numpy(), status, "nav_state")
                bad &= mode == 14
            yield Rule(
                f"{label} link lost",
                field,
                values,
                bad,
                0,
                detail="Loss follows an observed available link; no specific failsafe action is inferred.",
            )

    return _evaluate(
        "link_loss",
        "RC, GCS and Offboard links",
        topics,
        thresholds,
        sources,
        rules,
        [
            "Links absent throughout the recording are not classified as newly lost.",
            "When nav_state is logged, Offboard loss is evaluated only in OFFBOARD mode; a stopped stream after leaving this mode is not a flight-link alarm.",
        ],
    )


def detect_log_ending(topics: dict, thresholds: dict, metadata: dict | None) -> DetectorResult:
    name, title = "log_ending", "Recording ends in flight"
    end = (metadata or {}).get("duration_s")
    if end is None or not np.isfinite(end):
        return DetectorResult(name, title, UNAVAILABLE, "Log end time unavailable.")
    age_limit = thresholds[name]["max_state_age_s"]
    states = {}
    for topic, field in (("vehicle_status", "arming_state"), ("vehicle_land_detected", "landed")):
        df = _get(topics, topic)
        if df is None or field not in df:
            continue
        df = df.loc[df["time_s"] <= end].sort_values("time_s")
        if not df.empty and end - df["time_s"].iloc[-1] <= age_limit:
            states[field] = float(df[field].iloc[-1])
    if states.get("arming_state") == 1 or states.get("landed") == 1:
        return _result(name, title, [], [], thresholds, "Recent disarmed or landed state at recording end.")
    if states.get("arming_state") != ARMING_STATE_ARMED or states.get("landed") != 0:
        return DetectorResult(
            name, title, UNAVAILABLE, "Fresh armed and landed states are required to assess the recording end."
        )
    event = Anomaly(
        name,
        WARNING,
        "Log ends while armed and airborne",
        "Recording stops with recent armed and airborne states. Check log completeness, SD card, power and "
        "fault logs. Intentional logging stop or a truncated download is also possible; a crash is not proven.",
        _round(end),
        _round(end),
        topic="ulog",
        evidence=states,
    )
    notes = []
    if (metadata or {}).get("duration_scope") == "loaded_topics":
        notes.append(
            "End time is the last loaded topic sample; use --topics to verify the end across all logged topics."
        )
    return _result(name, title, [event], notes, thresholds, "")


def detect_rate_tracking(topics: dict, thresholds: dict) -> DetectorResult:
    name, title = "rate_tracking", "Angular rate tracking"
    requested = _get(topics, "vehicle_rates_setpoint", 2)
    measured = _get(topics, "vehicle_angular_velocity", 2)
    if requested is None or measured is None:
        return DetectorResult(name, title, UNAVAILABLE, "Angular velocity and rate setpoints are required.")
    pairs = {
        axis: (axis, f"xyz[{i}]")
        for i, axis in enumerate(("roll", "pitch", "yaw"))
        if axis in requested and f"xyz[{i}]" in measured
    }
    if not pairs:
        return DetectorResult(name, title, UNAVAILABLE, "No matching angular-rate fields.")
    aligned = align_signals(requested, measured, pairs)
    cfg = thresholds[name]

    def rules(df):
        for axis in pairs:
            v = np.degrees(np.abs(df[f"{axis}_error"].to_numpy()))
            yield Rule(
                f"{axis.capitalize()} rate tracking error",
                f"{axis}_error",
                v,
                v > cfg["warning_error_deg_s"],
                cfg["warning_error_deg_s"],
                "deg/s",
                critical_threshold=cfg["critical_error_deg_s"],
            )

    return _evaluate(name, title, topics, thresholds, [("vehicle_angular_velocity", aligned)], rules)
