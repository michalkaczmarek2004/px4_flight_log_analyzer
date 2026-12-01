"""Rule-based anomaly detection on preprocessed PX4 telemetry.

Each detector is a separate function that returns a DetectorResult:
    status      PASSED / ANOMALY when the check ran, UNAVAILABLE when the data it
                needs isn't in the log, NOT_APPLICABLE when the data is there but
                the situation never occurred (e.g. no position setpoints in flight),
                ERROR when the detector itself failed.
    anomalies   structured events (severity, time interval, measured value,
                threshold, description, evidence).
    notes       limitations that apply to this result.

Detectors only report what the telemetry shows. When other logged signals
coincide with an event (e.g. failsafe reason flags), they are attached as
evidence, never as a confirmed root cause.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.configuration import DEFAULT_THRESHOLDS as DEFAULT_THRESHOLDS, load_thresholds as load_thresholds
from src.detection import (
    ANOMALY as ANOMALY,
    CRITICAL,
    WARNING,
    INFO,
    PASSED as PASSED,
    UNAVAILABLE,
    NOT_APPLICABLE,
    ERROR,
    SEVERITY_ORDER,
    ARMING_STATE_ARMED,
    Anomaly as Anomaly,
    DetectorResult as DetectorResult,
    _get,
    _state_at,
    flight_mask,
    _intervals,
    _result,
    _round,
)
from src.telemetry import batteries, instances
from src.health import (
    detect_gps_quality,
    detect_imu_health,
    detect_control_allocation,
    detect_estimator_switches,
    detect_link_loss,
    detect_log_ending,
    detect_rate_tracking,
)
from src.preprocessing import align_signals
from src.validation import FIELD_SPECS, validate_fields, wrong_value_mask

# Topics the detectors use; pass to parser.load_topics together with the others.
ANOMALY_TOPICS = [
    "vehicle_local_position",
    "vehicle_local_position_setpoint",
    "vehicle_attitude",
    "battery_status",
    "vehicle_status",
    "vehicle_land_detected",
    "estimator_status",
    "estimator_selector_status",
    "failsafe_flags",
    "sensor_combined",
    "sensor_gps",
    "vehicle_gps_position",
    "vehicle_imu_status",
    "control_allocator_status",
    "vehicle_angular_velocity",
    "vehicle_rates_setpoint",
]


# vehicle_status.nav_state (PX4 v1.13+; 6-9 changed meaning between versions)
NAV_STATE_NAMES = {
    0: "MANUAL",
    1: "ALTCTL",
    2: "POSCTL",
    3: "AUTO_MISSION",
    4: "AUTO_LOITER",
    5: "AUTO_RTL",
    6: "POSITION_SLOW / AUTO_RCRECOVER",
    7: "AUTO_RTGS (old)",
    8: "AUTO_LANDENGFAIL (old)",
    9: "AUTO_LANDGPSFAIL (old)",
    10: "ACRO",
    12: "DESCEND",
    13: "TERMINATION",
    14: "OFFBOARD",
    15: "STAB",
    17: "AUTO_TAKEOFF",
    18: "AUTO_LAND",
    19: "AUTO_FOLLOW_TARGET",
    20: "AUTO_PRECLAND",
    21: "ORBIT",
    22: "AUTO_VTOL_TAKEOFF",
}
# Modes PX4 failsafes switch to; entering them is only flagged when the failsafe flag is set.
FAILSAFE_ACTION_MODES = {5, 8, 9, 12, 13, 18, 20}
TERMINATION = 13

# battery_status.warning
BATTERY_WARNINGS = {
    1: ("LOW", WARNING),
    2: ("CRITICAL", CRITICAL),
    3: ("EMERGENCY", CRITICAL),
    4: ("FAILED", CRITICAL),
    6: ("UNHEALTHY", WARNING),
}

# Boolean vehicle_status fields that older PX4 versions use to describe failsafe conditions.
STATUS_REASON_FIELDS = [
    "rc_signal_lost",
    "data_link_lost",
    "gcs_connection_lost",
    "offboard_lost",
    "engine_failure",
    "mission_failure",
    "geofence_violated",
    "high_latency_data_link_lost",
]

MESSAGE_SEVERITY = {
    "WARNING": WARNING,
    "ERROR": WARNING,
    "CRITICAL": CRITICAL,
    "ALERT": CRITICAL,
    "EMERGENCY": CRITICAL,
}


# ---------------------------------------------------------------------------
# 1. Sampling gaps
# ---------------------------------------------------------------------------


def detect_sampling_gaps(
    topics: dict[str, pd.DataFrame], thresholds: dict, dropouts: list[dict] | None = None
) -> DetectorResult:
    """Intervals between samples of periodic topics far longer than the topic's normal interval.

    Gaps that overlap in time across topics are merged into one event.
    """
    name, title = "sampling_gaps", "Sampling gaps"
    cfg = thresholds["sampling_gaps"]
    notes: list[str] = []
    checked = [key for name in cfg["topics"] for key, df in instances(topics, name) if len(df) >= 3]
    missing = [name for name in cfg["topics"] if not any(len(df) >= 3 for _, df in instances(topics, name))]
    if not checked:
        return DetectorResult(
            name,
            title,
            UNAVAILABLE,
            "None of the monitored topics are in the log.",
            notes=[f"Monitored topics: {', '.join(cfg['topics'])}"],
        )
    if missing:
        notes.append(f"Not checked (not logged): {', '.join(missing)}.")

    gaps = []  # (start, end, topic, median_dt, threshold)
    for topic in checked:
        t = np.sort(topics[topic]["time_s"].to_numpy())
        dt = np.diff(t)
        positive = dt[dt > 0]
        if not len(positive):
            continue
        median_dt = float(np.median(positive))
        limit = max(cfg["gap_factor"] * median_dt, cfg["min_gap_s"])
        for i in np.flatnonzero(dt > limit):
            gaps.append((t[i], t[i + 1], topic, median_dt, limit))

    gaps.sort()
    merged: list[list] = []
    for gap in gaps:
        if merged and gap[0] <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], gap[1])
            merged[-1][2].append(gap)
        else:
            merged.append([gap[0], gap[1], [gap]])

    anomalies = []
    for start, end, members in merged:
        longest = max(members, key=lambda g: g[1] - g[0])
        length = longest[1] - longest[0]
        affected = sorted({g[2] for g in members})
        overlapping = [d for d in (dropouts or []) if start - 0.5 <= d["time_s"] <= end + 0.5]
        evidence = {
            "topics": affected,
            "median_interval_s": {g[2]: round(g[3], 4) for g in members},
            "coincides_with_logging_dropout": bool(overlapping),
        }
        description = f"No samples for {length:.2f} s in {', '.join(affected)}."
        if overlapping:
            total = sum(d["duration_s"] for d in overlapping)
            evidence["dropout_duration_s"] = round(total, 3)
            description += f" A ULog logging dropout ({total:.2f} s) was recorded at the same time."
        anomalies.append(
            Anomaly(
                name,
                CRITICAL if length >= cfg["critical_gap_s"] else WARNING,
                "Telemetry gap",
                description,
                _round(start),
                _round(end),
                _round(length),
                _round(longest[4]),
                "s",
                longest[2],
                evidence,
            )
        )
    return _result(name, title, anomalies, notes, thresholds, f"No gaps in {len(checked)} periodic topic(s).")


# ---------------------------------------------------------------------------
# 2. Invalid telemetry
# ---------------------------------------------------------------------------


def detect_invalid_telemetry(raw_topics: dict[str, pd.DataFrame], thresholds: dict) -> DetectorResult:
    """Missing fields, NaN/inf and out-of-range values in fields the analysis relies on.

    Uses the raw (not preprocessed) data and the field rules in validation.FIELD_SPECS.
    PX4 'unknown' sentinels (e.g. -1 without a current sensor) mean the value is
    unavailable, not invalid, and are only listed in the notes.
    """
    name, title = "invalid_telemetry", "Invalid telemetry"
    cfg = thresholds["invalid_telemetry"]
    present = {n: df for n, df in raw_topics.items() if df.attrs.get("topic", n) in FIELD_SPECS}
    if not present:
        return DetectorResult(name, title, UNAVAILABLE, "No topics with field rules are in the log.")
    notes: list[str] = []
    anomalies: list[Anomaly] = []

    # Missing topics are a data-availability matter (other detectors report UNAVAILABLE);
    # missing or mistyped fields in a logged topic are telemetry problems.
    for issue in validate_fields(present):
        if issue.check != "fields":
            continue
        if "topic not found" in issue.message or "no samples" in issue.message:
            notes.append(f"{issue.topic}: {issue.message}.")
        elif issue.severity == "ERROR":
            anomalies.append(
                Anomaly(
                    name,
                    WARNING,
                    "Missing or mistyped field",
                    f"{issue.topic}: {issue.message}.",
                    0.0,
                    0.0,
                    topic=issue.topic,
                )
            )

    for key, df in present.items():
        spec = FIELD_SPECS[df.attrs.get("topic", key)]
        t = df["time_s"].to_numpy()
        row_invalid = np.zeros(len(df), dtype=bool)
        counts = {}
        # Without a current sensor (current_a = -1) PX4 integrates the placeholder, so
        # discharged_mah is not a measurement at all: unavailable rather than invalid.
        unmeasured = set()
        if "current_a" in df and "discharged_mah" in df and (df["current_a"] == -1).all():
            unmeasured.add("discharged_mah")
            notes.append(
                f"{key}.current_a is -1 (PX4 'unknown') in every sample; discharged_mah is not measured "
                "and was not checked."
            )
        for column, rule in spec.items():
            if not rule.required or column not in df.columns or column in unmeasured:
                continue
            values = df[column].astype(float)
            invalid = ~np.isfinite(values.to_numpy())
            wrong = wrong_value_mask(df[column], rule).reindex(df.index, fill_value=False).to_numpy()
            bad = invalid | wrong
            if rule.unknown is not None:
                unknown = values.to_numpy() == rule.unknown
                if unknown.all():
                    notes.append(
                        f"{key}.{column} is {rule.unknown:g} (PX4 'unknown') in every sample; checks using it are unavailable."
                    )
                bad &= ~unknown
            if bad.any():
                counts[column] = int(bad.sum())
                row_invalid |= bad
        if not row_invalid.any():
            continue
        fraction = row_invalid.mean()
        runs = _intervals(t, row_invalid, max_gap_s=np.inf)
        severity = CRITICAL if fraction > cfg["critical_fraction"] else WARNING
        anomalies.append(
            Anomaly(
                name,
                severity,
                "Invalid values",
                f"{key}: {int(row_invalid.sum())}/{len(df)} samples ({100 * fraction:.1f}%) have NaN, inf or "
                f"out-of-range values in {', '.join(counts)}, in {len(runs)} interval(s).",
                _round(t[runs[0][0]]),
                _round(t[runs[-1][1]]),
                _round(100 * fraction),
                _round(100 * cfg["critical_fraction"]),
                "%",
                key,
                {
                    "invalid_samples_per_field": counts,
                    "intervals": [[_round(t[a]), _round(t[b])] for a, b in runs[:20]],
                },
            )
        )
    return _result(name, title, anomalies, notes, thresholds, f"All required fields valid in {len(present)} topic(s).")


# ---------------------------------------------------------------------------
# 3. Logging dropouts
# ---------------------------------------------------------------------------


def detect_logging_dropouts(metadata: dict | None, thresholds: dict) -> DetectorResult:
    """ULog dropout records: the logger itself lost data (e.g. SD card too slow)."""
    name, title = "logging_dropouts", "Logging dropouts"
    if metadata is None or "dropouts" not in metadata:
        return DetectorResult(name, title, UNAVAILABLE, "Log metadata not available.")
    cfg = thresholds["logging_dropouts"]
    dropouts = metadata["dropouts"]
    total = sum(d["duration_s"] for d in dropouts)
    anomalies = [
        Anomaly(
            name,
            WARNING if d["duration_s"] >= cfg["warning_duration_s"] else INFO,
            "Logging dropout",
            f"The logger recorded a dropout of {d['duration_s']:.3f} s; messages from that interval are missing.",
            _round(d["time_s"]),
            _round(d["time_s"] + d["duration_s"]),
            _round(d["duration_s"]),
            _round(cfg["warning_duration_s"]),
            "s",
            "ulog",
        )
        for d in dropouts
    ]
    notes = []
    if metadata.get("file_corruption"):
        anomalies.append(
            Anomaly(
                name,
                WARNING,
                "ULog corruption detected",
                "pyulog detected corrupted records; recovered data may be incomplete.",
                0.0,
                0.0,
                topic="ulog",
                evidence={"summary": True},
            )
        )
    if total >= cfg["total_warning_s"]:
        anomalies.append(
            Anomaly(
                name,
                WARNING,
                "Total logging dropouts",
                f"{len(dropouts)} dropout(s) with {total:.2f} s of data lost in total.",
                _round(dropouts[0]["time_s"]),
                _round(dropouts[-1]["time_s"] + dropouts[-1]["duration_s"]),
                _round(total),
                _round(cfg["total_warning_s"]),
                "s",
                "ulog",
                {"summary": True},  # spans many dropouts; not highlighted as one interval on charts
            )
        )
    summary = (
        "No logging dropouts."
        if not dropouts
        else f"{len(dropouts)} dropout(s), {total:.2f} s total, below thresholds."
    )
    return _result(name, title, anomalies, notes, thresholds, summary)


# ---------------------------------------------------------------------------
# 4. Battery
# ---------------------------------------------------------------------------


def detect_battery_anomalies(topics: dict[str, pd.DataFrame], thresholds: dict) -> DetectorResult:
    """Check every measured battery, including auxiliary packs."""
    results = [_detect_battery_instance(key, df, thresholds) for key, df in batteries(topics)]
    if not results:
        return DetectorResult("battery", "Battery", UNAVAILABLE, "No battery_status instance reports a voltage.")
    if len(results) == 1:
        return results[0]
    return _result(
        "battery",
        "Battery",
        [a for r in results for a in r.anomalies],
        [n for r in results for n in r.notes],
        thresholds,
        f"No battery anomalies in {len(results)} packs.",
    )


def _detect_battery_instance(key: str, df: pd.DataFrame, thresholds: dict) -> DetectorResult:
    name, title = "battery", "Battery"
    cfg = thresholds["battery"]
    df = df[df["voltage_v"] > 0].sort_values("time_s")
    t = df["time_s"].to_numpy()
    notes = [f"Using {key}."] if key != "battery_status" else []
    anomalies: list[Anomaly] = []

    # PX4 battery warning state
    if "warning" in df:
        level = df["warning"].fillna(0).to_numpy().astype(int)
        for value, (label, severity) in BATTERY_WARNINGS.items():
            for a, b in _intervals(t, level == value, max_gap_s=np.inf):
                remaining = df["remaining"].iloc[a] if "remaining" in df else np.nan
                anomalies.append(
                    Anomaly(
                        name,
                        severity,
                        f"Battery warning {label}",
                        f"PX4 reported battery warning {label} for {t[b] - t[a]:.1f} s "
                        f"(voltage {df['voltage_v'].iloc[a]:.2f} V at onset).",
                        _round(t[a]),
                        _round(t[b]),
                        _round(value),
                        None,
                        "",
                        key,
                        {
                            "voltage_v": _round(df["voltage_v"].iloc[a]),
                            "remaining_pct": _round(remaining * 100) if remaining >= 0 else None,
                        },
                    )
                )
    else:
        notes.append("battery_status.warning not logged; PX4 warning state not checked.")

    voltage = df["voltage_v"].astype(float)
    if voltage.nunique() == 1:
        notes.append(
            f"Voltage is constant ({voltage.iloc[0]:.2f} V); it may be simulated or quantized. "
            "Constancy alone is not evidence that a low-voltage reading should be ignored."
        )

    cells = int(df["cell_count"].median()) if "cell_count" in df and df["cell_count"].notna().any() else 0
    low_ok, high_ok = cfg["plausible_cell_voltage_v"]
    if cells < 1 or not (low_ok <= voltage.median() / cells <= high_ok):
        notes.append(
            f"cell_count = {cells} gives an implausible cell voltage "
            f"({voltage.median() / max(cells, 1):.2f} V); per-cell voltage checks unavailable."
        )
        if "warning" not in df or not df["warning"].notna().any():
            return DetectorResult(
                name, title, UNAVAILABLE, "Neither per-cell voltage nor battery warnings can be evaluated.", notes=notes
            )
        return _result(name, title, anomalies, notes, thresholds, "No PX4 battery warnings.")

    # Smooth single-sample spikes, then work per cell.
    series = pd.Series(voltage.to_numpy(), index=pd.to_timedelta(t, unit="s"))
    smooth = series.rolling(pd.Timedelta(seconds=cfg["smoothing_window_s"])).median()
    per_cell = smooth.to_numpy() / cells

    limit = cfg["low_cell_voltage_warning_v"]
    for a, b in _intervals(t, per_cell < limit, cfg["low_cell_voltage_min_duration_s"]):
        lowest = float(np.nanmin(per_cell[a : b + 1]))
        severity = CRITICAL if lowest < cfg["low_cell_voltage_critical_v"] else WARNING
        anomalies.append(
            Anomaly(
                name,
                severity,
                "Low cell voltage",
                f"Cell voltage below {limit:.2f} V for {t[b] - t[a]:.1f} s (lowest {lowest:.2f} V, {cells} cells).",
                _round(t[a]),
                _round(t[b]),
                _round(lowest),
                _round(limit),
                "V/cell",
                key,
            )
        )

    window = pd.Timedelta(seconds=cfg["sudden_drop_window_s"])
    drop = (smooth.rolling(window).max() - smooth).to_numpy() / cells
    for a, b in _intervals(t, drop > cfg["sudden_drop_per_cell_v"]):
        worst = float(np.nanmax(drop[a : b + 1]))
        anomalies.append(
            Anomaly(
                name,
                WARNING,
                "Sudden voltage drop",
                f"Voltage fell {worst:.2f} V/cell ({worst * cells:.2f} V) within {cfg['sudden_drop_window_s']:.1f} s.",
                _round(t[a]),
                _round(t[b]),
                _round(worst),
                _round(cfg["sudden_drop_per_cell_v"]),
                "V/cell",
                key,
                {"cells": cells},
            )
        )
    return _result(name, title, anomalies, notes, thresholds, "No battery warnings, low voltage or sudden drops.")


# ---------------------------------------------------------------------------
# 5 + 6. Tracking errors
# ---------------------------------------------------------------------------


def _tracking(
    topics: dict[str, pd.DataFrame], thresholds: dict, name: str, title: str, axes: list[str]
) -> DetectorResult:
    cfg = thresholds[name]
    local_pos = _get(topics, "vehicle_local_position", 2)
    setpoint = _get(topics, "vehicle_local_position_setpoint", 2)
    if local_pos is None or setpoint is None:
        missing = [
            n
            for n, df in (("vehicle_local_position", local_pos), ("vehicle_local_position_setpoint", setpoint))
            if df is None
        ]
        return DetectorResult(name, title, UNAVAILABLE, f"Not logged: {', '.join(missing)}.")
    if any(a not in setpoint or a not in local_pos for a in axes):
        return DetectorResult(name, title, UNAVAILABLE, f"Position fields {axes} not logged.")

    # Synchronize: setpoint held at each position sample; stale setpoints become NaN.
    aligned = align_signals(setpoint, local_pos, axes)
    t = aligned["time_s"].to_numpy()
    if len(axes) == 1:
        error = np.abs(aligned[f"{axes[0]}_error"].to_numpy())
        signed = -aligned[f"{axes[0]}_error"].to_numpy()  # z is down: positive = above the setpoint
    else:
        error = np.hypot(aligned[f"{axes[0]}_error"], aligned[f"{axes[1]}_error"]).to_numpy()
        signed = None
    in_flight, notes = flight_mask(t, topics, thresholds)
    # NaN error: axis not controlled (PX4 NaN setpoint), stale setpoint or invalid (masked) position.
    valid = np.isfinite(error) & in_flight
    if not valid.any():
        return DetectorResult(
            name,
            title,
            NOT_APPLICABLE,
            "No in-flight samples with a valid setpoint for this axis (PX4 was not controlling it).",
            notes=notes,
        )
    dt = np.diff(t)
    covered = float(np.sum(dt[valid[:-1] & valid[1:]]))
    notes.append(f"Evaluated {covered:.1f} s with a valid setpoint in flight ({int(valid.sum())} samples).")

    anomalies = []
    exceed = valid & (error > cfg["warning_error_m"])
    for a, b in _intervals(t, exceed, cfg["min_duration_s"]):
        segment = error[a : b + 1]
        worst = float(np.nanmax(segment))
        evidence = {"mean_error_m": _round(np.nanmean(segment))}
        if signed is not None:
            evidence["mean_signed_error_m"] = _round(np.nanmean(signed[a : b + 1]))
            evidence["direction"] = "above setpoint" if evidence["mean_signed_error_m"] > 0 else "below setpoint"
        anomalies.append(
            Anomaly(
                name,
                CRITICAL if worst >= cfg["critical_error_m"] else WARNING,
                f"{title} exceeded",
                f"Error above {cfg['warning_error_m']:.1f} m for {t[b] - t[a]:.1f} s (max {worst:.2f} m).",
                _round(t[a]),
                _round(t[b]),
                _round(worst),
                _round(cfg["warning_error_m"]),
                "m",
                "vehicle_local_position",
                evidence,
            )
        )
    rms = float(np.sqrt(np.nanmean(error[valid] ** 2)))
    return _result(
        name,
        title,
        anomalies,
        notes,
        thresholds,
        f"No persistent error above {cfg['warning_error_m']:.1f} m (RMS {rms:.2f} m).",
    )


def detect_altitude_tracking(topics: dict[str, pd.DataFrame], thresholds: dict) -> DetectorResult:
    """Persistent difference between commanded and measured altitude (in flight, valid setpoint only)."""
    return _tracking(topics, thresholds, "altitude_tracking", "Altitude tracking", ["z"])


def detect_position_tracking(topics: dict[str, pd.DataFrame], thresholds: dict) -> DetectorResult:
    """Persistent horizontal (XY) position error (in flight, valid setpoint only)."""
    return _tracking(topics, thresholds, "position_tracking", "Position tracking", ["x", "y"])


# ---------------------------------------------------------------------------
# 7. Estimator resets
# ---------------------------------------------------------------------------

_RESETS = [
    # counter, delta columns, threshold key, unit, scale, label
    ("xy_reset_counter", ["delta_xy[0]", "delta_xy[1]"], "xy_jump_warning_m", "m", 1.0, "Horizontal position"),
    ("z_reset_counter", ["delta_z"], "z_jump_warning_m", "m", 1.0, "Vertical position"),
    ("vxy_reset_counter", ["delta_vxy[0]", "delta_vxy[1]"], "vxy_jump_warning_ms", "m/s", 1.0, "Horizontal velocity"),
    ("vz_reset_counter", ["delta_vz"], "vz_jump_warning_ms", "m/s", 1.0, "Vertical velocity"),
    ("heading_reset_counter", ["delta_heading"], "heading_jump_warning_deg", "deg", 180 / np.pi, "Heading"),
]


def detect_estimator_resets(topics: dict[str, pd.DataFrame], thresholds: dict) -> DetectorResult:
    """Increments of the EKF reset counters in vehicle_local_position, with the size of each reset."""
    name, title = "estimator_resets", "Estimator resets"
    cfg = thresholds["estimator_resets"]
    local_pos = _get(topics, "vehicle_local_position", 2)
    if local_pos is None:
        return DetectorResult(name, title, UNAVAILABLE, "vehicle_local_position not logged.")
    available = [r for r in _RESETS if r[0] in local_pos]
    if not available:
        return DetectorResult(name, title, UNAVAILABLE, "No reset counters in vehicle_local_position.")

    df = local_pos.sort_values("time_s")
    t = df["time_s"].to_numpy()
    in_flight, notes = flight_mask(t, topics, thresholds)
    anomalies = []
    for counter, deltas, key, unit, scale, label in available:
        values = df[counter].to_numpy(dtype=float)
        if values[0] > 0:
            notes.append(f"{counter} was already {int(values[0])} at log start (resets before logging began).")
        # uint8 counter: a wrap 255 -> 0 is still one increment.
        delta = np.mod(np.diff(values), 256)
        changed = np.flatnonzero(np.isfinite(delta) & (delta != 0)) + 1
        for i in changed:
            have = [c for c in deltas if c in df]
            magnitude = (
                float(np.sqrt(sum(df[c].iloc[i] ** 2 for c in have)) * scale) if len(have) == len(deltas) else np.nan
            )
            limit = cfg[key]
            severity = WARNING if (np.isfinite(magnitude) and magnitude >= limit and in_flight[i]) else INFO
            phase = "in flight" if in_flight[i] else "on the ground / disarmed"
            size = f"{magnitude:.2f} {unit}" if np.isfinite(magnitude) else "unknown size"
            anomalies.append(
                Anomaly(
                    name,
                    severity,
                    f"{label} reset",
                    f"EKF {label.lower()} reset of {size} ({phase}).",
                    _round(t[i]),
                    _round(t[i]),
                    _round(magnitude),
                    _round(limit),
                    unit,
                    "vehicle_local_position",
                    {"counter": counter, "in_flight": bool(in_flight[i])},
                )
            )
    return _result(name, title, anomalies, notes, thresholds, "No estimator resets during the log.")


# ---------------------------------------------------------------------------
# 8. Estimator quality
# ---------------------------------------------------------------------------


def _primary_estimator_status(topics: dict[str, pd.DataFrame]) -> tuple[str, pd.DataFrame] | None:
    """Follow the selector at each sample; a majority vote hides EKF failovers."""
    selector = _get(topics, "estimator_selector_status")
    if selector is None or "primary_instance" not in selector:
        df = _get(topics, "estimator_status", 2)
        return ("estimator_status", df) if df is not None else None
    selected = []
    for key, df in instances(topics, "estimator_status"):
        instance = df.attrs.get("instance", 0 if key == "estimator_status" else int(key.rsplit("_", 1)[-1]))
        active = _state_at(df["time_s"].to_numpy(), selector, "primary_instance") == instance
        if active.any():
            selected.append(df.loc[active])
    if not selected:
        return None
    return "estimator_status (active instance)", pd.concat(selected).sort_values("time_s", kind="stable")


def detect_estimator_quality(topics: dict[str, pd.DataFrame], thresholds: dict) -> DetectorResult:
    """In-flight periods with invalid estimates, poor accuracy (eph/epv) or rejected measurements."""
    name, title = "estimator_quality", "Estimator quality"
    cfg = thresholds["estimator_quality"]
    local_pos = _get(topics, "vehicle_local_position", 2)
    df = local_pos.sort_values("time_s") if local_pos is not None else pd.DataFrame({"time_s": []})
    t = df["time_s"].to_numpy()
    in_flight, notes = flight_mask(t, topics, thresholds)
    if local_pos is None:
        notes.append("vehicle_local_position unavailable; local accuracy and validity checks skipped.")
    checked = evaluated = False
    anomalies = []

    for flag in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid"):
        if flag not in df:
            continue
        finite = df[flag].isin([0, 1]).to_numpy()
        checked |= bool(finite.any())
        evaluated |= bool((finite & in_flight).any())
        for a, b in _intervals(t, in_flight & (df[flag].to_numpy() == 0), cfg["min_duration_s"]):
            anomalies.append(
                Anomaly(
                    name,
                    WARNING,
                    f"{flag} false in flight",
                    f"PX4 marked the estimate as invalid ({flag} = false) for {t[b] - t[a]:.1f} s in flight.",
                    _round(t[a]),
                    _round(t[b]),
                    _round(t[b] - t[a]),
                    _round(cfg["min_duration_s"]),
                    "s",
                    "vehicle_local_position",
                )
            )

    for column, limit_key in (("eph", "eph_warning_m"), ("epv", "epv_warning_m")):
        if column not in df:
            continue
        values = df[column].to_numpy(dtype=float)
        checked |= bool(np.isfinite(values).any())
        evaluated |= bool((np.isfinite(values) & in_flight).any())
        limit = cfg[limit_key]
        for a, b in _intervals(t, in_flight & (values > limit), cfg["min_duration_s"]):
            worst = float(np.nanmax(values[a : b + 1]))
            anomalies.append(
                Anomaly(
                    name,
                    WARNING,
                    f"Poor {column}",
                    f"Position accuracy {column} above {limit:.1f} m for {t[b] - t[a]:.1f} s (worst {worst:.2f} m).",
                    _round(t[a]),
                    _round(t[b]),
                    _round(worst),
                    _round(limit),
                    "m",
                    "vehicle_local_position",
                )
            )

    status = _primary_estimator_status(topics)
    if status is None:
        notes.append("estimator_status not logged; innovation test ratios not checked.")
    else:
        key, est = status
        est = est.sort_values("time_s")
        te = est["time_s"].to_numpy()
        est_flight, _ = flight_mask(te, topics, thresholds)
        for column in ("pos_test_ratio", "vel_test_ratio", "hgt_test_ratio", "hdg_test_ratio"):
            if column not in est:
                continue
            values = est[column].to_numpy(dtype=float)
            checked |= bool(np.isfinite(values).any())
            evaluated |= bool((np.isfinite(values) & est_flight).any())
            limit = cfg["test_ratio_warning"]
            for a, b in _intervals(te, est_flight & (values > limit), cfg["min_duration_s"]):
                worst = float(np.nanmax(values[a : b + 1]))
                anomalies.append(
                    Anomaly(
                        name,
                        WARNING,
                        f"{column} > {limit:g}",
                        f"EKF {column.split('_')[0]} measurements failed the innovation test for {te[b] - te[a]:.1f} s "
                        f"(max ratio {worst:.2f}).",
                        _round(te[a]),
                        _round(te[b]),
                        _round(worst),
                        _round(limit),
                        "",
                        key,
                    )
                )
    if not checked:
        return DetectorResult(name, title, UNAVAILABLE, "No finite estimator quality fields.", notes=notes)
    if not evaluated:
        return DetectorResult(name, title, NOT_APPLICABLE, "No estimator quality samples in flight.", notes=notes)
    return _result(
        name, title, anomalies, notes, thresholds, "Available estimator quality checks are within thresholds."
    )


# ---------------------------------------------------------------------------
# 9. Flight mode and failsafe events
# ---------------------------------------------------------------------------


def _nav_name(value: float) -> str:
    return NAV_STATE_NAMES.get(int(value), f"nav_state {int(value)}")


def _flags_set(topics: dict[str, pd.DataFrame], at: float) -> list[str]:
    """Reason flags that were true at time `at` (evidence only)."""
    flags = []
    status = _get(topics, "vehicle_status")
    if status is not None:
        for column in STATUS_REASON_FIELDS:
            if column in status and _state_at(np.array([at]), status, column)[0] == 1:
                flags.append(f"vehicle_status.{column}")
    failsafe_flags = _get(topics, "failsafe_flags")
    if failsafe_flags is not None:
        for column in failsafe_flags.columns:
            if column in ("time_s", "timestamp", "masked") or column.startswith("mode_req_"):
                continue
            if _state_at(np.array([at]), failsafe_flags, column)[0] == 1:
                flags.append(f"failsafe_flags.{column}")
    return flags


def detect_flight_events(
    topics: dict[str, pd.DataFrame], thresholds: dict, metadata: dict | None = None
) -> DetectorResult:
    """Arming, flight mode changes, PX4 failsafe periods and warning messages printed by PX4."""
    name, title = "flight_events", "Flight modes and failsafes"
    cfg = thresholds["flight_events"]
    status = _get(topics, "vehicle_status")
    messages = (metadata or {}).get("messages")
    if status is None and not messages:
        return DetectorResult(name, title, UNAVAILABLE, "vehicle_status and PX4 messages not available.")
    anomalies: list[Anomaly] = []
    notes: list[str] = []

    if status is not None:
        df = status.sort_values("time_s")
        t = df["time_s"].to_numpy()
        failsafe = df["failsafe"].fillna(0).to_numpy() == 1 if "failsafe" in df else np.zeros(len(df), bool)

        if "arming_state" in df:
            armed = df["arming_state"].to_numpy() == ARMING_STATE_ARMED
            for i in np.flatnonzero(armed[1:] != armed[:-1]) + 1:
                anomalies.append(
                    Anomaly(
                        name,
                        INFO,
                        "Armed" if armed[i] else "Disarmed",
                        "Vehicle armed." if armed[i] else "Vehicle disarmed.",
                        _round(t[i]),
                        _round(t[i]),
                        topic="vehicle_status",
                    )
                )

        if "nav_state" in df:
            nav = df["nav_state"].to_numpy(dtype=float)
            changes = np.flatnonzero(np.isfinite(nav[1:]) & np.isfinite(nav[:-1]) & (nav[1:] != nav[:-1])) + 1
            for i in changes:
                new, old = nav[i], nav[i - 1]
                if int(new) == TERMINATION:
                    severity = CRITICAL
                elif int(new) in FAILSAFE_ACTION_MODES and failsafe[i]:
                    severity = WARNING
                elif cfg["report_mode_changes"]:
                    severity = INFO
                else:
                    continue
                description = f"Flight mode {_nav_name(old)} -> {_nav_name(new)}."
                if int(new) in FAILSAFE_ACTION_MODES:
                    description += " PX4 failsafe flag was set." if failsafe[i] else " PX4 failsafe flag was not set."
                anomalies.append(
                    Anomaly(
                        name,
                        severity,
                        f"Mode {_nav_name(new)}",
                        description,
                        _round(t[i]),
                        _round(t[i]),
                        _round(new),
                        None,
                        "",
                        "vehicle_status",
                        {"from": _nav_name(old), "to": _nav_name(new), "failsafe_flag": bool(failsafe[i])},
                    )
                )
            notes.append("nav_state names follow PX4 v1.13+; values 6-9 changed meaning between versions.")
        else:
            notes.append("vehicle_status.nav_state not logged; mode changes not checked.")

        if "failsafe" in df:
            for a, b in _intervals(t, failsafe, max_gap_s=np.inf):
                end = t[b + 1] if b + 1 < len(t) else t[b]  # flag held until the next sample cleared it
                flags = _flags_set(topics, t[a])
                description = f"PX4 failsafe flag active for {end - t[a]:.1f} s."
                description += (
                    f" Flags set at onset: {', '.join(flags)} (observed together, not a confirmed cause)."
                    if flags
                    else " No failsafe reason flags were logged at onset."
                )
                anomalies.append(
                    Anomaly(
                        name,
                        WARNING,
                        "Failsafe active",
                        description,
                        _round(t[a]),
                        _round(end),
                        _round(end - t[a]),
                        None,
                        "s",
                        "vehicle_status",
                        {"flags_at_onset": flags},
                    )
                )
        else:
            notes.append("vehicle_status.failsafe not logged; failsafe periods not checked.")
    else:
        notes.append("vehicle_status not logged; arming, modes and failsafes not checked.")

    if messages:
        # Identical messages (PX4 repeats e.g. sensor timeouts) become one event with a count.
        grouped: dict[tuple[str, str], list[float]] = {}
        for message in messages:
            if message["level"] in cfg["message_levels"] and message["level"] in MESSAGE_SEVERITY:
                grouped.setdefault((message["level"], message["text"]), []).append(message["time_s"])
        disarmed_only = False
        for (level, text), times in grouped.items():
            severity = MESSAGE_SEVERITY[level]
            times.sort()
            states = (
                _state_at(np.array(times), status, "arming_state")
                if status is not None and "arming_state" in status
                else np.full(len(times), np.nan)
            )
            armed = states == ARMING_STATE_ARMED
            # Pre-arm check failures while disarmed are the vehicle refusing to arm, not a flight anomaly.
            if np.isin(states, [0, 1, 3, 4, 5]).all() and severity != CRITICAL:
                severity = INFO
                disarmed_only = True
            count = f" (x{len(times)})" if len(times) > 1 else ""
            description = text
            if len(times) > 1:
                shown = ", ".join(f"{x:.2f}" for x in times[:10]) + (" ..." if len(times) > 10 else "")
                description += f" — logged {len(times)} times, at t = {shown} s."
            # Messages are instants: the event is anchored at the first occurrence.
            anomalies.append(
                Anomaly(
                    name,
                    severity,
                    f"PX4 {level.lower()} message{count}",
                    description,
                    _round(times[0]),
                    _round(times[0]),
                    None,
                    None,
                    "",
                    "logged_messages",
                    {
                        "level": level,
                        "count": len(times),
                        "times_s": [_round(x) for x in times[:20]],
                        "while_armed": bool(armed.any()) if np.isfinite(states).all() or armed.any() else None,
                    },
                )
            )
        if disarmed_only:
            notes.append("PX4 warnings logged only while disarmed are listed as informational.")
    else:
        notes.append("PX4 text messages not available.")
    return _result(name, title, anomalies, notes, thresholds, "No failsafes or PX4 warnings.")


# ---------------------------------------------------------------------------


def run_detectors(
    topics: dict[str, pd.DataFrame], raw_topics: dict[str, pd.DataFrame], metadata: dict | None, thresholds: dict
) -> list[DetectorResult]:
    """Run every detector. A detector that fails is reported with status ERROR instead of aborting."""
    dropouts = (metadata or {}).get("dropouts")
    detectors = [
        ("sampling_gaps", "Sampling gaps", lambda: detect_sampling_gaps(topics, thresholds, dropouts)),
        ("invalid_telemetry", "Invalid telemetry", lambda: detect_invalid_telemetry(raw_topics, thresholds)),
        ("logging_dropouts", "Logging dropouts", lambda: detect_logging_dropouts(metadata, thresholds)),
        ("battery", "Battery", lambda: detect_battery_anomalies(topics, thresholds)),
        ("altitude_tracking", "Altitude tracking", lambda: detect_altitude_tracking(topics, thresholds)),
        ("position_tracking", "Position tracking", lambda: detect_position_tracking(topics, thresholds)),
        ("estimator_resets", "Estimator resets", lambda: detect_estimator_resets(topics, thresholds)),
        ("estimator_quality", "Estimator quality", lambda: detect_estimator_quality(topics, thresholds)),
        ("flight_events", "Flight modes and failsafes", lambda: detect_flight_events(topics, thresholds, metadata)),
        ("gps_quality", "GNSS quality and interference", lambda: detect_gps_quality(topics, thresholds)),
        ("imu_health", "IMU clipping and vibration", lambda: detect_imu_health(topics, thresholds, metadata)),
        ("control_allocation", "Control allocation", lambda: detect_control_allocation(topics, thresholds)),
        ("estimator_switches", "EKF instance switches", lambda: detect_estimator_switches(topics, thresholds)),
        ("link_loss", "RC, GCS and Offboard links", lambda: detect_link_loss(topics, thresholds)),
        ("log_ending", "Recording ends in flight", lambda: detect_log_ending(topics, thresholds, metadata)),
        ("rate_tracking", "Angular rate tracking", lambda: detect_rate_tracking(topics, thresholds)),
    ]
    results = []
    for name, title, run in detectors:
        try:
            results.append(run())
        except Exception as exc:  # keep the report usable; the failure is shown in it
            results.append(DetectorResult(name, title, ERROR, f"Detector failed: {type(exc).__name__}: {exc}"))
    return results


def all_anomalies(results: list[DetectorResult]) -> list[Anomaly]:
    return sorted((a for r in results for a in r.anomalies), key=lambda a: (a.start_s, SEVERITY_ORDER[a.severity]))
