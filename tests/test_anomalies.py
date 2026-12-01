from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import anomalies as an
from src.anomalies import (
    ANOMALY,
    CRITICAL,
    ERROR,
    INFO,
    NOT_APPLICABLE,
    PASSED,
    UNAVAILABLE,
    WARNING,
    detect_altitude_tracking,
    detect_battery_anomalies,
    detect_estimator_quality,
    detect_estimator_resets,
    detect_flight_events,
    detect_invalid_telemetry,
    detect_logging_dropouts,
    detect_position_tracking,
    detect_sampling_gaps,
    load_thresholds,
    run_detectors,
)

TH = an.DEFAULT_THRESHOLDS


def topic(name: str, time_s, **fields) -> pd.DataFrame:
    time_s = np.asarray(time_s, dtype=float)
    df = pd.DataFrame({"time_s": time_s, "timestamp": (time_s * 1e6 + 1_000_000).astype("uint64"), **fields})
    df.attrs["topic"] = name
    return df


def armed_status(start: float, end: float, armed_from: float = -np.inf, armed_to: float = np.inf, **fields):
    t = np.arange(start, end + 1e-9, 0.5)
    arming = np.where((t >= armed_from) & (t < armed_to), 2, 1)
    return topic("vehicle_status", t, arming_state=arming.astype("uint8"), **fields)


def local_pos(t, z=None, x=None, y=None, **fields):
    n = len(t)
    zeros = np.zeros(n)
    return topic(
        "vehicle_local_position",
        t,
        x=zeros if x is None else x,
        y=zeros if y is None else y,
        z=zeros if z is None else z,
        vx=zeros,
        vy=zeros,
        vz=zeros,
        xy_valid=np.ones(n, "int8"),
        z_valid=np.ones(n, "int8"),
        v_xy_valid=np.ones(n, "int8"),
        v_z_valid=np.ones(n, "int8"),
        **fields,
    )


# --- configuration ------------------------------------------------------------


def test_load_thresholds_merges_partial_file(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("altitude_tracking:\n  warning_error_m: 0.5\n", encoding="utf-8")
    th = load_thresholds(path)
    assert th["altitude_tracking"]["warning_error_m"] == 0.5
    assert th["altitude_tracking"]["critical_error_m"] == TH["altitude_tracking"]["critical_error_m"]
    assert th["battery"] == TH["battery"]


def test_load_thresholds_project_config_and_missing_file():
    th = load_thresholds(Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml")
    assert set(th) == set(TH)
    with pytest.raises(FileNotFoundError):
        load_thresholds("does/not/exist.yaml")


# --- 1. sampling gaps ---------------------------------------------------------


def test_sampling_gap_detected_and_merged_across_topics():
    t = np.concatenate([np.arange(0, 10, 0.1), np.arange(13, 20, 0.1)])  # 3 s gap
    topics = {
        "vehicle_local_position": local_pos(t),
        "vehicle_attitude": topic("vehicle_attitude", t),
    }
    result = detect_sampling_gaps(topics, TH, dropouts=[{"time_s": 10.0, "duration_s": 0.3}])
    assert result.status == ANOMALY
    [gap] = result.anomalies
    assert gap.severity == CRITICAL  # >= critical_gap_s
    assert gap.measured == pytest.approx(3.1, abs=0.01)
    assert gap.evidence["topics"] == ["vehicle_attitude", "vehicle_local_position"]
    assert gap.evidence["coincides_with_logging_dropout"] is True


def test_regular_sampling_passes_and_missing_topics_unavailable():
    t = np.arange(0, 20, 0.1)
    assert detect_sampling_gaps({"vehicle_local_position": local_pos(t)}, TH).status == PASSED
    assert detect_sampling_gaps({}, TH).status == UNAVAILABLE


# --- 2. invalid telemetry -----------------------------------------------------


def test_invalid_values_are_reported_with_intervals():
    t = np.arange(0, 10, 0.1)
    z = np.zeros(len(t))
    z[20:25] = np.nan
    voltage = np.full(len(t), 16.0)
    voltage[50] = 500.0  # outside 0..100 V
    topics = {
        "vehicle_local_position": local_pos(t, z=z),
        "battery_status": topic(
            "battery_status", t, voltage_v=voltage, remaining=np.full(len(t), 0.5), discharged_mah=np.full(len(t), -1.0)
        ),
    }
    result = detect_invalid_telemetry(topics, TH)
    assert result.status == ANOMALY
    by_topic = {a.topic: a for a in result.anomalies}
    assert by_topic["vehicle_local_position"].evidence["invalid_samples_per_field"] == {"z": 5}
    assert by_topic["battery_status"].evidence["invalid_samples_per_field"] == {"voltage_v": 1}
    # -1 everywhere = no current sensor: unavailable, not invalid
    assert any("discharged_mah" in n and "unknown" in n for n in result.notes)


def test_discharged_mah_without_current_sensor_is_unavailable_not_invalid():
    # Seen in sample10: current_a = -1 and PX4 integrates it into a negative discharged_mah.
    t = np.arange(0, 10, 0.1)
    battery = topic(
        "battery_status",
        t,
        voltage_v=np.full(len(t), 16.2),
        remaining=np.full(len(t), 0.99),
        discharged_mah=-np.linspace(0.5, 50, len(t)),
        current_a=np.full(len(t), -1.0),
    )
    result = detect_invalid_telemetry({"battery_status": battery}, TH)
    assert result.status == PASSED
    assert any("current_a" in n for n in result.notes)


def test_missing_required_field_is_reported():
    t = np.arange(0, 2, 0.1)
    df = local_pos(t).drop(columns=["vz"])
    result = detect_invalid_telemetry({"vehicle_local_position": df}, TH)
    assert any("vz" in a.description for a in result.anomalies)


def test_valid_telemetry_passes():
    t = np.arange(0, 5, 0.1)
    assert detect_invalid_telemetry({"vehicle_local_position": local_pos(t)}, TH).status == PASSED


# --- 3. logging dropouts ------------------------------------------------------


def test_logging_dropouts():
    assert detect_logging_dropouts(None, TH).status == UNAVAILABLE
    assert detect_logging_dropouts({"dropouts": []}, TH).status == PASSED

    small = detect_logging_dropouts({"dropouts": [{"time_s": 5.0, "duration_s": 0.02}]}, TH)
    assert small.status == PASSED and small.anomalies[0].severity == INFO

    big = detect_logging_dropouts(
        {"dropouts": [{"time_s": 5.0, "duration_s": 0.6}, {"time_s": 9.0, "duration_s": 0.6}]}, TH
    )
    assert big.status == ANOMALY
    assert any(a.evidence.get("summary") for a in big.anomalies)  # total > total_warning_s


# --- 4. battery ---------------------------------------------------------------


def _battery(t, voltage, warning=None, cells=4, name="battery_status"):
    n = len(t)
    return topic(
        name,
        t,
        voltage_v=np.asarray(voltage, float),
        remaining=np.full(n, 0.5),
        discharged_mah=np.full(n, 100.0),
        cell_count=np.full(n, cells, "uint8"),
        warning=np.zeros(n, "uint8") if warning is None else np.asarray(warning, "uint8"),
    )


def test_battery_warning_states():
    t = np.arange(0, 30, 0.5)
    warning = np.where(t >= 20, 2, np.where(t >= 10, 1, 0))
    voltage = 16.4 - t * 0.01
    result = detect_battery_anomalies({"battery_status": _battery(t, voltage, warning)}, TH)
    titles = {a.title: a for a in result.anomalies}
    assert titles["Battery warning LOW"].severity == WARNING
    assert titles["Battery warning CRITICAL"].severity == CRITICAL
    assert titles["Battery warning CRITICAL"].start_s == 20.0


def test_low_cell_voltage_and_sudden_drop():
    t = np.arange(0, 40, 0.1)
    voltage = np.full(len(t), 15.6)  # 3.9 V/cell
    voltage[t >= 20] = 12.4  # 3.1 V/cell: sudden drop and low voltage
    result = detect_battery_anomalies({"battery_status": _battery(t, voltage)}, TH)
    titles = [a.title for a in result.anomalies]
    assert "Sudden voltage drop" in titles
    low = next(a for a in result.anomalies if a.title == "Low cell voltage")
    assert low.severity == WARNING and low.measured == pytest.approx(3.1, abs=0.01)


def test_normal_discharge_has_no_battery_anomaly():
    t = np.arange(0, 300, 0.2)
    voltage = 16.8 - t * 0.004 + np.random.default_rng(0).normal(0, 0.02, len(t))  # 4.2 -> 3.9 V/cell
    assert detect_battery_anomalies({"battery_status": _battery(t, voltage)}, TH).status == PASSED


def test_battery_without_usable_data():
    t = np.arange(0, 10, 0.5)
    assert detect_battery_anomalies({}, TH).status == UNAVAILABLE
    assert detect_battery_anomalies({"battery_status": _battery(t, np.zeros(len(t)))}, TH).status == UNAVAILABLE
    # simulated: constant voltage -> no voltage alarms
    sim = detect_battery_anomalies({"battery_status": _battery(t, np.full(len(t), 16.0))}, TH)
    assert sim.status == PASSED and not sim.anomalies
    # cell_count 0 -> per-cell checks skipped with a note, no false alarm
    low = detect_battery_anomalies({"battery_status": _battery(t, np.linspace(16, 10, len(t)), cells=0)}, TH)
    assert low.status == PASSED and any("cell_count" in n for n in low.notes)


def test_battery_uses_instance_with_voltage():
    t = np.arange(0, 10, 0.5)
    topics = {
        "battery_status": _battery(t, np.zeros(len(t))),
        "battery_status_1": _battery(t, np.full(len(t), 16.0), np.full(len(t), 1)),
    }
    result = detect_battery_anomalies(topics, TH)
    assert any("battery_status_1" in n for n in result.notes)
    assert result.anomalies[0].topic == "battery_status_1"


# --- 5 + 6. tracking errors ---------------------------------------------------


def _tracking_topics(error_m: float, axis: str = "z", armed=True, setpoint_rate=5.0):
    t = np.arange(0, 30, 0.02)  # 50 Hz position
    sp_t = np.arange(0, 30, 1 / setpoint_rate)
    values = np.zeros(len(t))
    values[(t >= 10) & (t < 16)] = error_m  # 6 s persistent error
    pos = local_pos(t, **{axis: values})
    setpoint = topic(
        "vehicle_local_position_setpoint", sp_t, x=np.zeros(len(sp_t)), y=np.zeros(len(sp_t)), z=np.zeros(len(sp_t))
    )
    status = armed_status(0, 30) if armed else armed_status(0, 30, armed_from=100)
    return {"vehicle_local_position": pos, "vehicle_local_position_setpoint": setpoint, "vehicle_status": status}


def test_altitude_error_detected_after_synchronization():
    result = detect_altitude_tracking(_tracking_topics(-2.0), TH)  # z = -2 -> 2 m above setpoint
    assert result.status == ANOMALY
    [event] = result.anomalies
    assert event.severity == WARNING
    assert event.measured == pytest.approx(2.0)
    assert event.start_s == pytest.approx(10.0, abs=0.05) and event.end_s == pytest.approx(16.0, abs=0.05)
    assert event.evidence["direction"] == "above setpoint"


def test_large_altitude_error_is_critical():
    assert detect_altitude_tracking(_tracking_topics(-4.0), TH).anomalies[0].severity == CRITICAL


def test_tracking_ignores_disarmed_and_short_errors():
    assert detect_altitude_tracking(_tracking_topics(-2.0, armed=False), TH).status == NOT_APPLICABLE
    topics = _tracking_topics(0.0)
    pos = topics["vehicle_local_position"]
    pos.loc[(pos["time_s"] >= 5) & (pos["time_s"] < 6), "z"] = -3.0  # 1 s < min_duration_s
    assert detect_altitude_tracking(topics, TH).status == PASSED


def test_tracking_without_valid_setpoint():
    topics = _tracking_topics(-2.0)
    topics["vehicle_local_position_setpoint"]["z"] = np.nan  # PX4: axis not controlled
    assert detect_altitude_tracking(topics, TH).status == NOT_APPLICABLE
    del topics["vehicle_local_position_setpoint"]
    assert detect_altitude_tracking(topics, TH).status == UNAVAILABLE


def test_masked_position_is_not_a_tracking_error():
    topics = _tracking_topics(-2.0)
    topics["vehicle_local_position"]["z"] = np.where(topics["vehicle_local_position"]["z"] != 0, np.nan, 0.0)
    assert detect_altitude_tracking(topics, TH).status == PASSED


def test_position_error_xy():
    result = detect_position_tracking(_tracking_topics(3.0, axis="x"), TH)
    assert result.status == ANOMALY
    assert result.anomalies[0].measured == pytest.approx(3.0)


def test_setpoint_rate_difference_causes_no_false_error():
    # Setpoint at 2 Hz, position at 50 Hz, both zero: synchronized error must be zero.
    assert detect_position_tracking(_tracking_topics(0.0, axis="x", setpoint_rate=2.0), TH).status == PASSED


# --- 7. estimator resets ------------------------------------------------------


def _reset_topics(counter_values, delta_xy, armed=True):
    t = np.arange(len(counter_values)) * 0.1
    n = len(t)
    pos = local_pos(
        t,
        **{
            "xy_reset_counter": np.asarray(counter_values, "uint8"),
            "delta_xy[0]": np.asarray(delta_xy, float),
            "delta_xy[1]": np.zeros(n),
        },
    )
    status = armed_status(0, t[-1] + 1) if armed else armed_status(0, t[-1] + 1, armed_from=1e9)
    return {"vehicle_local_position": pos, "vehicle_status": status}


def test_estimator_reset_in_flight_is_warning():
    counters = [3] * 10 + [4] * 10
    deltas = [0.0] * 10 + [5.0] + [0.0] * 9
    result = detect_estimator_resets(_reset_topics(counters, deltas), TH)
    [event] = result.anomalies
    assert event.severity == WARNING and event.measured == pytest.approx(5.0) and event.start_s == pytest.approx(1.0)
    assert any("already 3" in n for n in result.notes)


def test_estimator_reset_on_ground_or_small_is_info_and_wrap_counts():
    counters = [255] * 5 + [0] * 5  # uint8 wrap
    deltas = [0.0] * 5 + [5.0] + [0.0] * 4
    result = detect_estimator_resets(_reset_topics(counters, deltas, armed=False), TH)
    assert result.status == PASSED and [a.severity for a in result.anomalies] == [INFO]


def test_estimator_resets_unavailable():
    assert detect_estimator_resets({}, TH).status == UNAVAILABLE


# --- 8. estimator quality -----------------------------------------------------


def test_estimator_quality_eph_and_flags_in_flight_only():
    t = np.arange(0, 30, 0.1)
    eph = np.where((t >= 10) & (t < 15), 8.0, 1.0)
    xy_valid = np.where(t < 3, 0, 1).astype("int8")  # invalid only before arming
    pos = local_pos(t, eph=eph, epv=np.ones(len(t)))
    pos["xy_valid"] = xy_valid
    topics = {"vehicle_local_position": pos, "vehicle_status": armed_status(0, 30, armed_from=5)}
    result = detect_estimator_quality(topics, TH)
    assert [a.title for a in result.anomalies] == ["Poor eph"]
    assert result.anomalies[0].measured == pytest.approx(8.0)


def test_estimator_test_ratio():
    t = np.arange(0, 20, 0.1)
    ratio = np.where((t >= 5) & (t < 9), 1.5, 0.2)
    topics = {
        "vehicle_local_position": local_pos(t),
        "estimator_status": topic("estimator_status", t, pos_test_ratio=ratio),
        "vehicle_status": armed_status(0, 20),
    }
    titles = [a.title for a in detect_estimator_quality(topics, TH).anomalies]
    assert titles == ["pos_test_ratio > 1"]


# --- 9. flight modes and failsafes --------------------------------------------


def test_failsafe_with_evidence_and_mode_changes():
    t = np.arange(0, 20, 0.5)
    nav = np.where(t >= 10, 5, 2)  # POSCTL -> AUTO_RTL at t=10
    failsafe = (t >= 10).astype("int8")
    rc_lost = (t >= 9.5).astype("int8")
    status = armed_status(
        0, 19.5, armed_from=1, nav_state=nav.astype("uint8"), failsafe=failsafe, rc_signal_lost=rc_lost
    )
    result = detect_flight_events({"vehicle_status": status}, TH, {"messages": []})
    assert result.status == ANOMALY
    rtl = next(a for a in result.anomalies if a.title == "Mode AUTO_RTL")
    assert rtl.severity == WARNING and rtl.evidence["failsafe_flag"] is True
    failsafe_event = next(a for a in result.anomalies if a.title == "Failsafe active")
    assert failsafe_event.evidence["flags_at_onset"] == ["vehicle_status.rc_signal_lost"]
    assert "not a confirmed cause" in failsafe_event.description
    assert any(a.title == "Armed" and a.severity == INFO for a in result.anomalies)


def test_commanded_rtl_without_failsafe_is_info_and_termination_critical():
    t = np.arange(0, 10, 0.5)
    nav = np.select([t >= 8, t >= 4], [13, 5], 2).astype("uint8")
    status = armed_status(0, 9.5, nav_state=nav, failsafe=np.zeros(len(t), "int8"))
    result = detect_flight_events({"vehicle_status": status}, TH, None)
    severities = {a.title: a.severity for a in result.anomalies}
    assert severities["Mode AUTO_RTL"] == INFO
    assert severities["Mode TERMINATION"] == CRITICAL


def test_px4_messages_grouped_and_downgraded_when_disarmed():
    status = armed_status(0, 20, armed_from=10)
    messages = [
        {"time_s": 2.0, "level": "WARNING", "text": "Preflight Fail: Baro"},
        {"time_s": 3.0, "level": "WARNING", "text": "Preflight Fail: Baro"},
        {"time_s": 12.0, "level": "ERROR", "text": "MAG #0 failed: TIMEOUT!"},
        {"time_s": 15.0, "level": "INFO", "text": "Takeoff detected"},
    ]
    result = detect_flight_events({"vehicle_status": status}, TH, {"messages": messages})
    msgs = [a for a in result.anomalies if a.topic == "logged_messages"]
    assert len(msgs) == 2  # INFO-level message not reported
    preflight = next(a for a in msgs if "Preflight" in a.description)
    assert preflight.severity == INFO and preflight.evidence["count"] == 2
    assert next(a for a in msgs if "MAG" in a.description).severity == WARNING


def test_flight_events_unavailable():
    assert detect_flight_events({}, TH, None).status == UNAVAILABLE


# --- runner -------------------------------------------------------------------


def test_run_detectors_with_no_data_reports_every_check():
    results = run_detectors({}, {}, None, TH)
    assert len(results) == 16
    assert {r.status for r in results} <= {UNAVAILABLE, NOT_APPLICABLE}


def test_run_detectors_isolates_a_failing_detector(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bad data")

    monkeypatch.setattr(an, "detect_battery_anomalies", boom)
    results = {r.name: r for r in run_detectors({}, {}, None, TH)}
    assert results["battery"].status == ERROR and "bad data" in results["battery"].summary
    assert results["sampling_gaps"].status == UNAVAILABLE


def test_detectors_on_real_log():
    from src import metrics, parser, preprocessing, visualization

    data = Path(__file__).resolve().parent.parent / "data" / "sample12.ulg"
    names = sorted(set(metrics.REQUIRED_TOPICS + visualization.PLOT_TOPICS + an.ANOMALY_TOPICS))
    raw, metadata = parser.load_log(data, names)
    results = {r.name: r for r in run_detectors(preprocessing.preprocess(raw), raw, metadata, TH)}

    assert all(r.status != ERROR for r in results.values())
    gap = max(results["sampling_gaps"].anomalies, key=lambda a: a.measured)
    assert gap.severity == CRITICAL and gap.measured == pytest.approx(11.72, abs=0.05)
    assert results["logging_dropouts"].status == ANOMALY
    assert any(a.title == "Failsafe active" for a in results["flight_events"].anomalies)
    reset = next(a for a in results["estimator_resets"].anomalies if a.severity == WARNING)
    assert reset.title == "Horizontal position reset" and reset.start_s == pytest.approx(245.45, abs=0.05)
    # simulated battery (constant 16 V): no voltage alarms
    assert not [a for a in results["battery"].anomalies if a.severity != INFO]
