import numpy as np
import pandas as pd

from src.configuration import load_thresholds
from src.expected_ranges import evaluate_expected_ranges, draw_expected_range_boxes
from src.visualization import create_figures, highlight_anomalies
from src.detection import Anomaly
from src import report


def tracking(values, t=None):
    t = np.arange(len(values)) * 0.1 if t is None else np.asarray(t)
    measured = pd.DataFrame({"time_s": t, "x": 0.0, "y": 0.0, "z": values})
    requested = measured.assign(z=0.0)
    return {"vehicle_local_position": measured, "vehicle_local_position_setpoint": requested}


def test_tolerance_and_persistence_reject_small_deviations_and_spikes():
    th = load_thresholds(None)
    assert not evaluate_expected_ranges(tracking(np.full(60, 1.10)), th, {})
    spike = np.zeros(60)
    spike[20] = 10
    assert not evaluate_expected_ranges(tracking(spike), th, {})
    found = evaluate_expected_ranges(tracking(np.full(60, 1.3)), th, {})
    assert len(found) == 1
    # NED z = +1.3 m is 1.3 m below the setpoint: the capped lower limit -1.15 m is crossed.
    assert found[0]["row"] == 2 and found[0]["effective_limit"] == -1.15
    assert found[0]["direction"] == "below" and found[0]["reason"] == "configured limit"


def test_ground_missing_samples_and_gaps_break_evidence():
    th = load_thresholds(None)
    topics = tracking(np.full(60, 2.0))
    topics["vehicle_land_detected"] = pd.DataFrame({"time_s": [0.0, 6.0], "landed": 1})
    assert not evaluate_expected_ranges(topics, th, {})
    t = np.r_[np.arange(5) * 0.1, 5 + np.arange(5) * 0.1]
    assert not evaluate_expected_ranges(tracking(np.full(10, 2.0), t), th, {})
    assert not evaluate_expected_ranges(tracking(np.full(60, np.nan)), th, {})


def test_red_boxes_and_yellow_altitude_events_only_target_vertical_panel():
    topics = tracking(np.full(60, 2.0))
    figures = create_figures(topics)
    highlight_anomalies(figures, [Anomaly("altitude_tracking", "warning", "Altitude", "", 0, 5)])
    yellow = [s for s in figures["tracking_error"].layout.shapes if s.type == "rect"]
    assert yellow and all(s.yref == "y2 domain" for s in yellow)
    draw_expected_range_boxes(figures, evaluate_expected_ranges(topics, load_thresholds(None), {}))
    red = [s for s in figures["tracking_error"].layout.shapes if s.line.color == "#d03b3b"]
    assert red and all(s.yref == "y2" for s in red)
    assert all(s.y0 < -1.5 and s.y1 < -1.5 for s in red)


def test_vibration_unit_guard_and_instance_routing():
    df = pd.DataFrame({"time_s": np.arange(60) * 0.1, "accel_vibration_metric": 6.0})
    df.attrs["topic"] = "vehicle_imu_status"
    topics = {"vehicle_imu_status_1": df}
    th = load_thresholds(None)
    assert not evaluate_expected_ranges(topics, th, {"firmware": "v1.12.3"})
    findings = evaluate_expected_ranges(topics, th, {"firmware": "v1.17.0"})
    assert findings[0]["chart"] == "imu_health_vehicle_imu_status_1"
    assert abs(findings[0]["effective_limit"] - 5.635) < 1e-9


def test_report_findings_are_collapsed_english_sections(tmp_path):
    data = report.build_report({}, {}, [], [], {}, load_thresholds(None))
    data["flight_review"] = [
        {
            "title": "Priority: recurring vibration on both accelerometers",
            "observation": "Evidence",
            "recommendation": "Inspect mounts",
        }
    ]
    html = report.write_html(data, {}, tmp_path / "test.html").read_text(encoding="utf-8")
    assert '<details class="finding">' in html
    assert '<details class="finding" open' not in html
    assert "Priority: recurring vibration on both accelerometers" in html
    assert "anomaly-frame" not in html
    assert "Wnioski" not in html and "Co sprawdzić" not in html


def _velocity(vz, dt=0.1):
    t = np.arange(len(vz)) * dt
    return {"vehicle_local_position": pd.DataFrame({"time_s": t, "vx": 0.0, "vy": 0.0, "vz": vz})}


def test_normal_band_frames_only_outstanding_data_with_tolerance():
    rng = np.random.default_rng(0)
    vz = rng.normal(0, 0.1, 600)  # 60 s of ordinary hover noise
    th = load_thresholds(None)
    bands = []
    assert not evaluate_expected_ranges(_velocity(vz), th, {}, bands)
    band = next(b for b in bands if b["field"] == "vertical_speed")
    assert band["lower_limit"] < band["normal_low"] < band["normal_high"] < band["upper_limit"]
    vz[300:315] = -2.0  # 1.5 s climb at 2 m/s (NED, up is negative)
    found = [f for f in evaluate_expected_ranges(_velocity(vz), th, {}) if f["field"] == "vertical_speed"]
    assert len(found) == 1
    hit = found[0]
    assert hit["direction"] == "above" and hit["reason"] == "normal band" and hit["base_limit"] is None
    assert 29.5 <= hit["start_s"] <= 30.5 and hit["peak"] == 2.0 and hit["exceedance"] > 0


def test_minimum_band_width_ignores_constant_signals_and_tolerance_is_applied():
    th = load_thresholds(None)
    bands = []
    vz = np.zeros(300)
    vz[100:105] = -0.1  # short tiny step: within the 0.5 m/s minimum width x tolerance
    assert not evaluate_expected_ranges(_velocity(vz), th, {}, bands)
    band = next(b for b in bands if b["field"] == "vertical_speed")
    assert band["normal_low"] == band["normal_high"] == 0
    assert abs(band["upper_limit"] - 0.5 * th["expected_ranges"]["tolerance_fraction"]) < 1e-9


def test_satellite_count_only_flags_drops():
    # Outstanding data must be rare (< 2.5% of the flight here) or it becomes the normal band.
    sats = np.full(900, 20.0)
    sats[100:115] = 30.0  # more satellites is never outstanding
    sats[500:515] = 8.0
    df = pd.DataFrame({"time_s": np.arange(900) * 0.1, "satellites_used": sats, "eph": 0.5})
    df.attrs["topic"] = "sensor_gps"
    found = evaluate_expected_ranges({"sensor_gps": df}, load_thresholds(None), {})
    assert [(f["field"], f["direction"]) for f in found] == [("satellites_used", "below")]
    assert found[0]["chart"] == "gps_quality_sensor_gps" and found[0]["row"] == 1


def test_normal_band_is_shaded_on_its_own_panel():
    topics = tracking(np.r_[np.zeros(30), np.full(30, 0.2)])
    figures = create_figures(topics)
    bands = []
    evaluate_expected_ranges(topics, load_thresholds(None), {}, bands)
    draw_expected_range_boxes(figures, [], bands)
    shaded = [s for s in figures["tracking_error"].layout.shapes if s.fillcolor == "rgba(46,160,67,0.07)"]
    assert {s.yref for s in shaded} == {"y", "y2"}


def test_percentiles_are_validated(tmp_path):
    import pytest

    bad = tmp_path / "bad.yaml"
    bad.write_text("expected_ranges:\n  normal_percentiles: [5, 150]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_thresholds(bad)
    bad.write_text("expected_ranges:\n  normal_percentiles: [95, 5]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_thresholds(bad)
