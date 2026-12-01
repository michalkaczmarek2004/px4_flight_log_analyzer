"""Shared anomaly model and vectorized time-series helpers."""

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

# --- severities / statuses -----------------------------------------------------
CRITICAL = "critical"
WARNING = "warning"
INFO = "info"
SEVERITY_ORDER = {CRITICAL: 0, WARNING: 1, INFO: 2}

PASSED = "passed"
ANOMALY = "anomaly"
UNAVAILABLE = "unavailable"
NOT_APPLICABLE = "not_applicable"
ERROR = "error"


ARMING_STATE_ARMED = 2


@dataclass
class Anomaly:
    detector: str
    severity: str
    title: str
    description: str
    start_s: float
    end_s: float
    measured: float | None = None
    threshold: float | None = None
    unit: str = ""
    topic: str = ""
    evidence: dict = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class DetectorResult:
    name: str
    title: str
    status: str
    summary: str
    anomalies: list[Anomaly] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _get(topics: dict[str, pd.DataFrame], name: str, min_samples: int = 1) -> pd.DataFrame | None:
    df = topics.get(name)
    return df if df is not None and len(df) >= min_samples else None


def _state_at(t: np.ndarray, source: pd.DataFrame, column: str) -> np.ndarray:
    """Value of `column` held from the last source sample at or before each t (NaN before the first)."""
    src = source.sort_values("time_s", kind="stable")
    ts = src["time_s"].to_numpy()
    values = src[column].to_numpy(dtype=float)
    i = np.searchsorted(ts, t, side="right") - 1
    out = np.full(len(t), np.nan)
    ok = i >= 0
    out[ok] = values[i[ok]]
    return out


def flight_mask(t: np.ndarray, topics: dict[str, pd.DataFrame], thresholds: dict) -> tuple[np.ndarray, list[str]]:
    """True where the vehicle is armed and not landed. Falls back to all-True (with a note)."""
    notes = []
    mask = np.ones(len(t), dtype=bool)
    if not thresholds["general"]["evaluate_in_flight_only"]:
        return mask, notes
    status = _get(topics, "vehicle_status")
    if status is not None and "arming_state" in status:
        mask &= _state_at(t, status, "arming_state") == ARMING_STATE_ARMED
    else:
        notes.append("Arming state unavailable (vehicle_status missing); evaluated over the whole log.")
    landed = _get(topics, "vehicle_land_detected")
    if landed is not None and "landed" in landed:
        mask &= _state_at(t, landed, "landed") == 0
    else:
        notes.append("Land detector unavailable; time on the ground while armed is included.")
    return mask, notes


def _intervals(
    t: np.ndarray, mask: np.ndarray, min_duration_s: float = 0.0, max_gap_s: float | None = None
) -> list[tuple[int, int]]:
    """Index pairs (first, last) of runs where mask is True.

    A run is split where consecutive samples are more than max_gap_s apart
    (missing data is not evidence of a persistent condition).
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    if max_gap_s is None:
        dt = np.diff(t)
        max_gap_s = 5 * float(np.median(dt[dt > 0])) if (dt > 0).any() else np.inf
    gaps = np.diff(t) > max_gap_s
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1] | gaps])
    ends = np.flatnonzero(mask & np.r_[~mask[1:] | gaps, True])
    return [(int(a), int(b)) for a, b in zip(starts, ends) if t[b] - t[a] >= min_duration_s]


def _cap(anomalies: list[Anomaly], thresholds: dict, notes: list[str]) -> list[Anomaly]:
    limit = thresholds["general"]["max_events_per_detector"]
    anomalies = sorted(anomalies, key=lambda a: (SEVERITY_ORDER[a.severity], a.start_s))
    if len(anomalies) > limit:
        notes.append(f"{len(anomalies) - limit} further event(s) not listed (max_events_per_detector={limit}).")
        anomalies = anomalies[:limit]
    return sorted(anomalies, key=lambda a: a.start_s)


def _result(
    name: str, title: str, anomalies: list[Anomaly], notes: list[str], thresholds: dict, passed_summary: str
) -> DetectorResult:
    anomalies = _cap(anomalies, thresholds, notes)
    serious = [a for a in anomalies if a.severity in (CRITICAL, WARNING)]
    if serious:
        critical = sum(a.severity == CRITICAL for a in serious)
        summary = f"{len(serious)} anomaly event(s)" + (f", {critical} critical" if critical else "")
        return DetectorResult(name, title, ANOMALY, summary, anomalies, notes)
    if anomalies:
        passed_summary += f" ({len(anomalies)} informational event(s))"
    return DetectorResult(name, title, PASSED, passed_summary, anomalies, notes)


def _round(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if not np.isfinite(value) else round(value, 4)
