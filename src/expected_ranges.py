"""Normal-range checks that draw red boxes around outstanding signal data.

For every covered signal the analyzer derives a *normal band* from the flight itself:
the configured percentiles (default 2.5th-97.5th) of the in-flight samples. The band is
widened by a tolerance (``tolerance_fraction`` x band width, never less than the
signal's minimum width) and, where a configured engineering limit exists, capped by
that limit + the same tolerance fraction. Sustained, median-smoothed samples outside
the resulting band are reported and boxed. Everything inside the band is normal data.

Why per flight: the corpus survey (docs/CORPUS_SURVEY.md) shows that absolute levels
differ by orders of magnitude between airframes (vibration, speed, CPU load), so one
fixed range cannot describe "normal" for every log. The absolute caps keep a whole
flight that is uniformly bad (e.g. high vibration throughout) from defining its own
normal. PX4 documents signal interpretation, not universal airframe limits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.detection import _intervals, flight_mask
from src.preprocessing import align_signals, calculate_horizontal_speed, quaternion_to_euler
from src.telemetry import instances

SOURCE = "https://docs.px4.io/main/en/log/flight_review"
MIN_REFERENCE_SAMPLES = 20  # fewer in-flight samples: no normal band, only the absolute limit
BOX_COLOR = "#d03b3b"
BAND_FILL = "rgba(46,160,67,0.07)"
BAND_LINE = "rgba(46,160,67,0.45)"


@dataclass
class _Signal:
    chart: str
    row: int
    field: str
    unit: str
    t: np.ndarray
    values: np.ndarray
    side: str  # "upper", "lower" or "both": which excursions count as outstanding
    min_span: float  # smallest normal-band width, so near-constant signals don't flag noise
    limit: float | None = None  # configured engineering limit on |value|, if any


def _signals(topics: dict, thresholds: dict, metadata: dict | None) -> list[_Signal]:
    out: list[_Signal] = []

    def add(df, values, *args, **kwargs):
        out.append(
            _Signal(
                t=df["time_s"].to_numpy(dtype=float),
                values=np.asarray(values, dtype=float),
                **dict(zip(("chart", "row", "field", "unit", "side", "min_span"), args)),
                **kwargs,
            )
        )

    local = topics.get("vehicle_local_position")
    setpoint = topics.get("vehicle_local_position_setpoint")
    if local is not None and {"vx", "vy", "vz"} <= set(local):
        add(local, calculate_horizontal_speed(local), "velocity", 1, "horizontal_speed", "m/s", "upper", 0.5)
        add(local, -local["vz"], "velocity", 2, "vertical_speed", "m/s", "both", 0.5)
    if local is not None and setpoint is not None:
        for axes, detector, row in [(["x", "y"], "position_tracking", 1), (["z"], "altitude_tracking", 2)]:
            if set(axes) <= set(local) & set(setpoint):
                aligned = align_signals(setpoint, local, axes)
                if axes == ["z"]:
                    values, side, span = -aligned.z_error.to_numpy(), "both", 0.3
                else:
                    values, side, span = np.hypot(aligned.x_error, aligned.y_error).to_numpy(), "upper", 0.5
                limit = thresholds[detector]["warning_error_m"]
                add(aligned, values, "tracking_error", row, detector, "m", side, span, limit=limit)

    attitude = topics.get("vehicle_attitude")
    if attitude is not None and len(attitude) >= 2 and {f"q[{i}]" for i in range(4)} <= set(attitude):
        euler = quaternion_to_euler(attitude)
        add(euler, euler["roll_deg"], "attitude", 1, "roll", "deg", "both", 5.0)
        add(euler, euler["pitch_deg"], "attitude", 2, "pitch", "deg", "both", 5.0)

    # Before PX4 1.13 the vibration metric had other units: keep the band, drop the m/s² limit.
    version = re.match(r"v?(\d+)\.(\d+)", str((metadata or {}).get("firmware", "")))
    modern = bool(version) and (int(version[1]), int(version[2])) >= (1, 13)
    for key, df in instances(topics, "vehicle_imu_status"):
        if "accel_vibration_metric" in df and df["accel_vibration_metric"].notna().any():
            limit = thresholds["imu_health"]["accel_vibration_warning_ms2"] if modern else None
            unit = "m/s²" if modern else "metric"
            add(
                df,
                df.accel_vibration_metric,
                f"imu_health_{key}",
                1,
                "accel_vibration_metric",
                unit,
                "upper",
                1.0,
                limit=limit,
            )

    gps_sources = list(instances(topics, "sensor_gps")) or list(instances(topics, "vehicle_gps_position"))
    for key, df in gps_sources:
        # Rows must match visualization.plot_diagnostic_fields for the GNSS chart.
        fields = [
            f
            for f in ("fix_type", "satellites_used", "eph", "jamming_state", "spoofing_state")
            if f in df and df[f].notna().any()
        ]
        if "satellites_used" in fields:
            add(
                df,
                df.satellites_used,
                f"gps_quality_{key}",
                fields.index("satellites_used") + 1,
                "satellites_used",
                "count",
                "lower",
                3.0,
            )
        if "eph" in fields:
            add(
                df,
                df.eph,
                f"gps_quality_{key}",
                fields.index("eph") + 1,
                "eph",
                "m",
                "upper",
                0.5,
                limit=thresholds["gps_quality"]["eph_warning_m"],
            )
    return out


def _band(signal: _Signal, airborne: np.ndarray, cfg: dict) -> dict | None:
    """Normal band [normal_low, normal_high] and the tolerance-widened limits [lower, upper]."""
    tolerance = cfg["tolerance_fraction"]
    reference = signal.values[airborne & np.isfinite(signal.values)]
    lower, upper = -np.inf, np.inf
    normal_low = normal_high = None
    if len(reference) >= MIN_REFERENCE_SAMPLES:
        normal_low, normal_high = (float(v) for v in np.percentile(reference, cfg["normal_percentiles"]))
        margin = tolerance * max(normal_high - normal_low, signal.min_span)
        if signal.side in ("both", "lower"):
            lower = normal_low - margin
        if signal.side in ("both", "upper"):
            upper = normal_high + margin
    capped = signal.limit * (1 + tolerance) if signal.limit is not None else None
    if capped is not None:
        upper = min(upper, capped)
        if signal.side == "both":
            lower = max(lower, -capped)
    if normal_low is None and capped is None:
        return None
    return {
        "chart": signal.chart,
        "row": signal.row,
        "field": signal.field,
        "unit": signal.unit,
        "normal_low": normal_low,
        "normal_high": normal_high,
        "lower_limit": float(lower) if np.isfinite(lower) else None,
        "upper_limit": float(upper) if np.isfinite(upper) else None,
        "base_limit": signal.limit,
        "capped_limit": capped,
    }


def evaluate_expected_ranges(topics, thresholds, metadata, bands: list | None = None) -> list[dict]:
    """Sustained excursions outside each signal's normal band (+ tolerance).

    If ``bands`` is a list, the evaluated band of every covered signal is appended to it
    (also for signals without findings) so the plots can shade the normal range.
    """
    cfg = thresholds["expected_ranges"]
    findings = []
    for signal in _signals(topics, thresholds, metadata):
        t, values = signal.t, signal.values
        if len(t) < 3:
            continue
        airborne, _ = flight_mask(t, topics, thresholds)
        band = _band(signal, airborne, cfg)
        if band is None:
            continue
        if bands is not None:
            bands.append(band)
        lower = band["lower_limit"] if band["lower_limit"] is not None else -np.inf
        upper = band["upper_limit"] if band["upper_limit"] is not None else np.inf
        # Causal median smoothing; missing samples and ground periods still break evidence.
        smooth = (
            pd.Series(values, index=pd.to_timedelta(t, unit="s"))
            .rolling(pd.Timedelta(seconds=cfg["smoothing_window_s"]), min_periods=1)
            .median()
            .to_numpy()
        )
        high = smooth > upper
        low = smooth < lower
        bad = airborne & np.isfinite(values) & (high | low)
        for a, b in _intervals(t, bad, cfg["min_duration_s"]):
            if b - a + 1 < cfg["min_samples"]:
                continue
            segment = values[a : b + 1]
            above = bool(high[a : b + 1].sum() >= low[a : b + 1].sum())
            peak = float(np.nanmax(segment) if above else np.nanmin(segment))
            limit = upper if above else lower
            scale = max(abs(limit), signal.min_span)
            padding = max(float(np.nanmax(segment) - np.nanmin(segment)) * 0.1, scale * 0.05)
            findings.append(
                {
                    **band,
                    "start_s": float(t[a]),
                    "end_s": float(t[b]),
                    "y_min": float(np.nanmin(segment) - padding),
                    "y_max": float(np.nanmax(segment) + padding),
                    "direction": "above" if above else "below",
                    "peak": peak,
                    "peak_abs": float(np.nanmax(np.abs(segment))),
                    "exceedance": float(peak - limit),
                    "effective_limit": float(limit),
                    "reason": "configured limit"
                    if band["capped_limit"] is not None and abs(limit) == band["capped_limit"]
                    else "normal band",
                    "tolerance_fraction": cfg["tolerance_fraction"],
                    "min_duration_s": cfg["min_duration_s"],
                    "source": SOURCE,
                    "basis": "Normal band = in-flight percentiles of this log, widened by the tolerance; "
                    "configured engineering limits cap it where defined. Not a universal safety limit.",
                }
            )
    return findings


def draw_expected_range_boxes(figures, findings, bands=()):
    """Shade each signal's tolerated normal range and frame the outstanding data in red."""
    for band in bands:
        fig = figures.get(band["chart"])
        if fig is None:
            continue
        low = band["lower_limit"] if band["lower_limit"] is not None else band["normal_low"]
        high = band["upper_limit"] if band["upper_limit"] is not None else band["normal_high"]
        if low is None or high is None or not high > low:
            continue
        fig.add_hrect(
            y0=low,
            y1=high,
            fillcolor=BAND_FILL,
            line={"color": BAND_LINE, "width": 1, "dash": "dot"},
            layer="below",
            row=band["row"],
            col=1,
        )
    for finding in findings:
        fig = figures.get(finding["chart"])
        if fig is None:
            continue
        row = finding["row"]
        fig.add_shape(
            type="rect",
            x0=finding["start_s"],
            x1=finding["end_s"],
            y0=finding["y_min"],
            y1=finding["y_max"],
            line={"color": BOX_COLOR, "width": 2},
            fillcolor="rgba(0,0,0,0)",
            row=row,
            col=1,
        )
        fig.add_annotation(
            x=finding["start_s"],
            y=finding["y_max"],
            text="Anomaly",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font={"color": "#b22222", "size": 10},
            bgcolor="rgba(255,255,255,0.9)",
            row=row,
            col=1,
        )
