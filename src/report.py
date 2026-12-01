"""Present results: console summaries, and the HTML + JSON engineering report."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.anomalies import (
    ANOMALY,
    CRITICAL,
    ERROR as DETECTOR_ERROR,
    INFO as INFO_EVENT,
    NOT_APPLICABLE,
    PASSED,
    UNAVAILABLE,
    WARNING as WARNING_EVENT,
    DetectorResult,
    all_anomalies,
)
from src.px4_topics import UNKNOWN
from src.advice import build_advice
from src.validation import ERROR, INFO, WARNING, Issue

SCHEMA_VERSION = 2
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

METRIC_LABELS = {
    "log_duration_s": ("Log duration", "s"),
    "armed_time_s": ("Armed time", "s"),
    "max_altitude_m": ("Max local height", "m"),
    "min_altitude_m": ("Min local height", "m"),
    "altitude_range_m": ("Height range", "m"),
    "max_horizontal_speed_ms": ("Max horizontal speed", "m/s"),
    "mean_horizontal_speed_ms": ("Mean horizontal speed", "m/s"),
    "max_climb_rate_ms": ("Max climb rate", "m/s"),
    "max_descent_rate_ms": ("Max descent rate", "m/s"),
    "mean_vertical_speed_ms": ("Mean |vertical speed|", "m/s"),
    "position_rmse_m": ("Position RMSE", "m"),
    "position_max_error_m": ("Position max error", "m"),
    "horizontal_rmse_m": ("Horizontal RMSE", "m"),
    "horizontal_max_error_m": ("Horizontal max error", "m"),
    "vertical_rmse_m": ("Vertical RMSE", "m"),
    "vertical_max_error_m": ("Vertical max error", "m"),
    "position_error_samples": ("Position error samples", ""),
    "position_error_coverage_pct": ("Position error coverage", "%"),
    "voltage_start_v": ("Battery voltage start", "V"),
    "voltage_end_v": ("Battery voltage end", "V"),
    "voltage_min_v": ("Battery voltage min", "V"),
    "voltage_drop_v": ("Battery voltage drop", "V"),
    "remaining_start_pct": ("Battery remaining start", "%"),
    "remaining_end_pct": ("Battery remaining end", "%"),
    "battery_used_pct": ("Battery used", "%"),
    "discharged_mah": ("Battery discharged", "mAh"),
}

# Always true for this tool; detector-specific limitations come from DetectorResult.notes.
GENERAL_LIMITATIONS = [
    "Local height is H = -z relative to the EKF origin, which is not necessarily the takeoff point or the ground.",
    "Thresholds are generic defaults unless a config file says otherwise; tune them for the airframe and mission.",
    "Detectors report signals that coincide with an event as evidence only; root causes are not inferred.",
    "Tracking anomaly detectors use the configured flight-phase filter; summary metrics and plots cover the recording.",
    "Battery summary metrics use the first measured pack; battery detectors inspect every measured pack.",
    "Charts are downsampled for display (min/max per bucket, so peaks are kept); metrics use all samples.",
]

CHART_ORDER = ["altitude", "velocity", "position", "tracking_error", "attitude", "battery"]


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------


def print_topics(summary: pd.DataFrame) -> None:
    """Print the table from parser.list_topics."""
    unknown = int((summary["category"] == UNKNOWN).sum())
    print(f"Topics: {summary['topic'].nunique()} topics, {len(summary)} instances, {unknown} UNKNOWN")
    print(f"  {'topic':<40} {'inst':>4}  {'category':<13} {'samples':>8} {'start_s':>9} {'end_s':>9} {'rate_hz':>8}")
    for row in summary.itertuples():
        print(
            f"  {row.topic:<40} {row.instance:>4}  {row.category:<13} {row.samples:>8} "
            f"{row.start_s:>9.2f} {row.end_s:>9.2f} {row.rate_hz:>8.1f}"
        )


def print_validation(issues: list[Issue]) -> None:
    if not issues:
        print("Validation: no issues found")
        return
    counts = {s: sum(i.severity == s for i in issues) for s in (ERROR, WARNING, INFO)}
    print(f"Validation: {counts[ERROR]} error(s), {counts[WARNING]} warning(s), {counts[INFO]} info")
    for issue in issues:
        print(f"  {issue.severity:<8} [{issue.check}] {issue.topic}: {issue.message}")


def print_masked(topics: dict[str, pd.DataFrame]) -> None:
    """Print what preprocessing.filter_invalid_samples masked in each topic."""
    masked = {name: df for name, df in topics.items() if df.attrs.get("masked")}
    if not masked:
        print("Preprocessing: no samples masked")
        return
    print("Preprocessing: masked as NaN (rows kept)")
    for name, df in sorted(masked.items()):
        rows = int(df["masked"].sum())
        print(f"  {name}: {rows}/{len(df)} rows affected")
        for column, reason, count in df.attrs["masked"]:
            print(f"    {column:<24} {count:>7}  {reason}")


def print_metrics(metrics: dict[str, float]) -> None:
    print("Flight metrics:")
    for key, value in metrics.items():
        label, unit = METRIC_LABELS.get(key, (key, ""))
        if unit:
            print(f"  {label:<26} {value:>10.2f} {unit}")
        else:  # counts
            print(f"  {label:<26} {value:>10.0f}")


def print_sample_rates(rates: pd.DataFrame) -> None:
    """Print the table from metrics.compute_sample_rates."""
    print("Sample rates:")
    print(
        f"  {'topic':<34} {'samples':>8} {'mean_hz':>8} {'nominal_hz':>10} {'max_gap_s':>9} {'jitter_s':>9} {'regular':>8}"
    )
    for name, row in rates.iterrows():
        print(
            f"  {name:<34} {row['samples']:>8.0f} {row.get('mean_rate_hz', float('nan')):>8.1f} "
            f"{row.get('nominal_rate_hz', float('nan')):>10.1f} {row.get('max_interval_s', float('nan')):>9.3f} "
            f"{row.get('jitter_s', float('nan')):>9.4f} {row.get('regularity_pct', float('nan')):>7.1f}%"
        )


def print_anomalies(results: list[DetectorResult]) -> None:
    print("Anomaly detection:")
    for result in results:
        print(f"  {result.title:<28} {result.status:<15} {result.summary}")
        for anomaly in result.anomalies:
            if anomaly.severity != INFO_EVENT:
                detail = f": {anomaly.description[:90]}" if anomaly.topic == "logged_messages" else ""
                print(
                    f"      {anomaly.severity:<8} t={anomaly.start_s:.2f}-{anomaly.end_s:.2f} s  {anomaly.title}{detail}"
                )


# ---------------------------------------------------------------------------
# Report data (JSON)
# ---------------------------------------------------------------------------


def json_safe(value):
    """Recursively convert numpy / pandas values to JSON types; NaN and inf become None."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


def _data_quality(issues: list[Issue], topics: dict[str, pd.DataFrame], sample_rates: pd.DataFrame | None) -> dict:
    masked = []
    invalid_timestamps = {}
    for name, df in sorted(topics.items()):
        for column, reason, count in df.attrs.get("masked", []):
            masked.append({"topic": name, "field": column, "reason": reason, "samples": count, "of": len(df)})
        if df.attrs.get("invalid_timestamps"):
            invalid_timestamps[name] = df.attrs["invalid_timestamps"]
    rates = []
    if sample_rates is not None and not sample_rates.empty:
        for name, row in sample_rates.iterrows():
            rates.append({"topic": name, **row.to_dict()})
    return {
        "validation_issues": [vars(i) for i in issues],
        "masked_samples": masked,
        "dropped_zero_timestamps": invalid_timestamps,
        "removed_duplicate_timestamps": {
            key: df.attrs["duplicate_timestamps"] for key, df in topics.items() if df.attrs.get("duplicate_timestamps")
        },
        "sample_rates": rates,
        "topics_analysed": sorted(topics),
    }


def build_report(
    metadata: dict,
    metrics: dict[str, float],
    results: list[DetectorResult],
    issues: list[Issue],
    topics: dict[str, pd.DataFrame],
    thresholds: dict,
    config_path: str | None = None,
    sample_rates: pd.DataFrame | None = None,
) -> dict:
    """Everything the HTML and JSON reports contain, as JSON-safe data."""
    anomalies = all_anomalies(results)
    severities = {s: sum(a.severity == s for a in anomalies) for s in (CRITICAL, WARNING_EVENT, INFO_EVENT)}
    statuses = {
        s: sum(r.status == s for r in results) for s in (PASSED, ANOMALY, NOT_APPLICABLE, UNAVAILABLE, DETECTOR_ERROR)
    }
    evaluated = statuses[PASSED] + statuses[ANOMALY]
    if severities[CRITICAL]:
        overall = "critical"
    elif severities[WARNING_EVENT]:
        overall = "warning"
    elif statuses[DETECTOR_ERROR] or any(i.severity == ERROR for i in issues):
        overall = "incomplete"
    elif evaluated == 0:
        overall = "insufficient data"
    else:
        overall = "no anomalies"

    limitations = list(GENERAL_LIMITATIONS)
    for result in results:
        if result.status in (UNAVAILABLE, NOT_APPLICABLE, DETECTOR_ERROR):
            limitations.append(f"{result.title}: not evaluated ({result.status.replace('_', ' ')}) - {result.summary}")
    if evaluated < len(results):
        limitations.append(
            f"Only {evaluated} of {len(results)} checks could be evaluated; missing checks do not imply healthy flight."
        )

    messages = metadata.get("messages", [])
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": {
            **{k: v for k, v in metadata.items() if k != "messages"},
            "message_count": len(messages),
            "messages": messages,
        },
        "summary": {
            "overall": overall,
            "anomalies_by_severity": severities,
            "detectors_by_status": statuses,
            "detectors_evaluated": evaluated,
            "detectors_total": len(results),
            "analysis_incomplete": statuses[DETECTOR_ERROR] > 0 or any(i.severity == ERROR for i in issues),
        },
        "metrics": {
            key: {
                "value": value,
                "label": METRIC_LABELS.get(key, (key, ""))[0],
                "unit": METRIC_LABELS.get(key, (key, ""))[1],
            }
            for key, value in metrics.items()
        },
        "anomalies": [vars(a) for a in anomalies],
        "recommendations": build_advice(results),
        "detectors": [
            {
                "name": r.name,
                "title": r.title,
                "status": r.status,
                "summary": r.summary,
                "notes": r.notes,
                "anomaly_count": sum(a.severity != INFO_EVENT for a in r.anomalies),
                "info_count": sum(a.severity == INFO_EVENT for a in r.anomalies),
            }
            for r in results
        ],
        "data_quality": _data_quality(issues, topics, sample_rates),
        "configuration": {"thresholds_file": str(config_path) if config_path else None, "thresholds": thresholds},
        "limitations": limitations,
    }
    return json_safe(report)


def write_json(report: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path


def load_review_notes(path: str | Path, metadata: dict) -> list[dict]:
    """Load explicit flight-specific observations, bound to the log name and start time."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("file") != metadata.get("file")
        or data.get("start_us") != metadata.get("start_us")
    ):
        raise ValueError("Review notes do not match the input log")
    sections = data.get("sections")
    if not isinstance(sections, list) or not all(
        isinstance(s, dict) and all(isinstance(s.get(key), str) for key in ("title", "observation", "recommendation"))
        for s in sections
    ):
        raise ValueError("Review notes require sections with title, observation and recommendation")
    return sections


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_html(report: dict, figures: dict, path: str | Path) -> Path:
    """Render the HTML report; plotly.js is embedded once so the file works offline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    charts = []
    ordered = [k for k in CHART_ORDER if k in figures] + [k for k in figures if k not in CHART_ORDER]
    for i, key in enumerate(ordered):
        charts.append(
            {
                "key": key,
                "html": figures[key].to_html(
                    full_html=False, include_plotlyjs=(i == 0), config={"displaylogo": False, "responsive": True}
                ),
            }
        )
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), autoescape=select_autoescape(["html", "j2"]))
    env.filters["fmt"] = _fmt
    html = env.get_template("report.html.j2").render(
        report=report,
        charts=charts,
        config_yaml=yaml.safe_dump(report["configuration"]["thresholds"], sort_keys=False),
    )
    path.write_text(html, encoding="utf-8")
    return path
