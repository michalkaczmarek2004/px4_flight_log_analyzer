from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import main
from src import anomalies, metrics, parser, preprocessing, report, validation, visualization
from src.configuration import load_thresholds
from src.detection import DetectorResult, ERROR, _intervals, flight_mask


@pytest.mark.parametrize(
    "text",
    [
        "battery: null",
        "battery: {typo: 2}",
        "general: {max_events_per_detector: 0}",
        "general: {max_events_per_detector: true}",
        "general: {evaluate_in_flight_only: 1}",
        "battery: {smoothing_window_s: .nan}",
        "battery: {plausible_cell_voltage_v: [4.5, 2.5]}",
        "altitude_tracking: {critical_error_m: 0.5}",
        "invalid_telemetry: {critical_fraction: 2}",
        "false",
        "[]",
        "flight_events: {message_levels: [WARNNG]}",
    ],
)
def test_bad_thresholds_fail_before_analysis(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_thresholds(path)


def test_zero_only_timestamps_are_removed():
    df = pd.DataFrame({"timestamp": [0, 0]})
    clean = preprocessing.preprocess({"empty": df})["empty"]
    assert clean.empty and clean.attrs["invalid_timestamps"] == 2


def test_preprocessing_orders_and_deduplicates_without_mutating_raw():
    df = pd.DataFrame({"timestamp": [2_000_000, 1_000_000, 2_000_000], "z": [1.0, 2.0, 3.0]})
    clean = preprocessing.preprocess({"vehicle_local_position": df})["vehicle_local_position"]
    assert clean["z"].tolist() == [2.0, 3.0] and len(df) == 3


def test_nan_validity_flag_masks_estimate_and_land_state_is_not_airborne():
    df = pd.DataFrame({"z": [5.0], "z_valid": [np.nan]})
    assert preprocessing.filter_invalid_samples(df, "vehicle_local_position")["z"].isna().all()
    topics = {"vehicle_land_detected": pd.DataFrame({"time_s": [2.0], "landed": [0]})}
    assert flight_mask(np.array([0.0, 2.0]), topics, load_thresholds(None))[0].tolist() == [False, True]


def test_linear_exact_sample_does_not_inherit_next_nan():
    df = pd.DataFrame({"time_s": [0.0, 1.0], "z": [2.0, np.nan]})
    assert preprocessing.align_signals(df, df, ["z"], method="linear")["z_requested"].iloc[0] == 2


def test_duplicate_only_setpoint_has_no_estimated_sampling_period():
    req = pd.DataFrame({"time_s": [1.0, 1.0], "z": [1.0, 2.0]})
    measured = pd.DataFrame({"time_s": [1.0, 1.1], "z": [3.0, 3.0]})
    result = preprocessing.align_signals(req, measured, ["z"])
    assert result["z_requested"].tolist() == [2.0]


def test_partial_topics_still_produce_metrics_and_figures():
    topics = {"vehicle_local_position": pd.DataFrame({"time_s": [0, 1], "z": [-1.0, -2.0]})}
    assert metrics.compute_metrics(topics)["max_altitude_m"] == 2
    assert set(visualization.create_figures(topics)) == {"altitude"}


def test_secondary_battery_is_used_consistently_and_all_packs_are_checked():
    topics = {}
    for instance, voltage, warning in [(0, 0.0, 0), (1, 16.0, 0), (2, 15.0, 2)]:
        key = parser.topic_key("battery_status", instance)
        df = pd.DataFrame({"time_s": [0.0, 1.0], "voltage_v": voltage, "warning": warning})
        df.attrs.update(topic="battery_status", instance=instance)
        topics[key] = df
    assert metrics.compute_metrics(topics)["voltage_min_v"] == 16
    figures = visualization.create_figures(topics)
    assert figures["battery"].layout.meta["topic"] == "battery_status_1"
    results = anomalies.detect_battery_anomalies(topics, load_thresholds(None))
    assert any(a.topic == "battery_status_2" for a in results.anomalies)
    visualization.highlight_anomalies(figures, results.anomalies)
    assert not figures["battery"].layout.shapes
    assert figures["battery_battery_status_2"].layout.shapes
    issues = validation.validate_fields(topics)
    assert any(i.topic == "battery_status_2" and "missing required" in i.message for i in issues)
    assert not any(i.topic == "battery_status" and "not found" in i.message for i in issues)


def test_primary_estimator_follows_switches_and_never_falls_back_to_inactive():
    topics = {"estimator_selector_status": pd.DataFrame({"time_s": [0, 3], "primary_instance": [0, 1]})}
    for i in [0, 1]:
        df = pd.DataFrame({"time_s": np.arange(6), "pos_test_ratio": float(i)})
        df.attrs.update(topic="estimator_status", instance=i)
        topics[parser.topic_key("estimator_status", i)] = df
    _, selected = anomalies._primary_estimator_status(topics)
    assert selected["pos_test_ratio"].tolist() == [0, 0, 0, 1, 1, 1]
    del topics["estimator_status_1"]
    assert anomalies._primary_estimator_status(topics)[1]["time_s"].max() == 2


def test_invalid_mode_and_reset_counter_do_not_generate_phantom_events():
    df = pd.DataFrame({"time_s": [0.0, 1.0, 2.0], "nav_state": [2.0, np.nan, 5.0]})
    result = anomalies.detect_flight_events({"vehicle_status": df}, load_thresholds(None))
    assert not result.anomalies and result.status != ERROR
    pos = pd.DataFrame({"time_s": [0, 1, 2], "xy_reset_counter": [0, np.nan, 0]})
    assert not anomalies.detect_estimator_resets({"vehicle_local_position": pos}, load_thresholds(None)).anomalies


def test_failed_detector_never_produces_green_verdict():
    result = DetectorResult("failed", "Failed", ERROR, "Boom")
    data = report.build_report({}, {}, [result], [], {}, load_thresholds(None))
    assert data["summary"]["overall"] == "incomplete" and data["summary"]["analysis_incomplete"]


def test_parser_timezone_offset_is_not_interpreted_as_1970_date(monkeypatch):
    ulog = SimpleNamespace(
        msg_info_dict={"time_ref_utc": 3600},
        start_timestamp=1_000_000,
        last_timestamp=2_000_000,
        data_list=[],
        dropouts=[],
        logged_messages=[],
        file_corruption=False,
    )
    monkeypatch.setattr(parser, "_open", lambda *args: ulog)
    _, metadata = parser.load_log("test.ulg")
    assert metadata["utc_start"] is None and metadata["utc_offset_s"] == 3600


def test_parser_derives_utc_from_gnss_clock():
    gps = SimpleNamespace(
        name="sensor_gps",
        data={
            "time_utc_usec": np.array([1_700_000_000_000_000]),
            "timestamp": np.array([3_000_000]),
            "fix_type": np.array([3]),
        },
    )
    value = parser._utc_start(SimpleNamespace(data_list=[gps], start_timestamp=1_000_000))
    assert pd.Timestamp(value).value // 1000 == 1_699_999_998_000_000


def test_intervals_match_reference_on_randomized_masks_with_gaps():
    rng = np.random.default_rng(3)
    for _ in range(40):
        t = np.cumsum(rng.choice([0.1, 0.2, 3.0], 200))
        mask = rng.random(200) > 0.3
        expected, start = [], None
        for i, value in enumerate(mask):
            if start is not None and (not value or t[i] - t[i - 1] > 1):
                if t[i - 1] - t[start] >= 0.3:
                    expected.append((start, i - 1))
                start = None
            if value and start is None:
                start = i
        if start is not None and t[-1] - t[start] >= 0.3:
            expected.append((start, len(t) - 1))
        assert _intervals(t, mask, 0.3, 1) == expected


def test_cli_rejects_report_path_collision_before_reading_input(tmp_path):
    with pytest.raises(ValueError, match="different"):
        main.main(["-i", "missing.ulg", "-o", str(tmp_path / "x.json")])


def test_constant_low_voltage_is_not_assumed_to_be_simulation():
    df = pd.DataFrame({"time_s": np.arange(5), "voltage_v": 11.6, "cell_count": 4})
    result = anomalies.detect_battery_anomalies({"battery_status": df}, load_thresholds(None))
    assert any(a.title == "Low cell voltage" and a.severity == "critical" for a in result.anomalies)


def test_estimator_quality_without_local_position_still_checks_ratios():
    df = pd.DataFrame({"time_s": np.arange(5), "hdg_test_ratio": 2.0})
    result = anomalies.detect_estimator_quality({"estimator_status": df}, load_thresholds(None))
    assert any(a.title == "hdg_test_ratio > 1" for a in result.anomalies)
    assert (
        anomalies.detect_estimator_quality(
            {"vehicle_local_position": df.drop(columns="hdg_test_ratio")}, load_thresholds(None)
        ).status
        == "unavailable"
    )


def test_corrupt_log_is_reported_even_without_dropout_records():
    result = anomalies.detect_logging_dropouts({"file_corruption": True, "dropouts": []}, load_thresholds(None))
    assert any(a.title == "ULog corruption detected" for a in result.anomalies)


def test_single_cell_battery_is_supported():
    df = pd.DataFrame({"time_s": np.arange(5), "voltage_v": np.linspace(3.2, 3.1, 5), "cell_count": 1})
    result = anomalies.detect_battery_anomalies({"battery_status": df}, load_thresholds(None))
    assert any(a.title == "Low cell voltage" for a in result.anomalies)


def test_invalid_quaternion_never_becomes_plausible_attitude():
    df = pd.DataFrame({"time_s": [0], **{f"q[{i}]": [0.0] for i in range(4)}})
    assert preprocessing.quaternion_to_euler(df)[["roll_deg", "pitch_deg", "yaw_deg"]].isna().all().all()


def test_report_escapes_untrusted_px4_messages(tmp_path):
    text = '<script>alert("log")</script>'
    data = report.build_report(
        {"messages": [{"time_s": 0, "level": "ERROR", "text": text}]}, {}, [], [], {}, load_thresholds(None)
    )
    html = report.write_html(data, {}, tmp_path / "safe.html").read_text(encoding="utf-8")
    assert text not in html and "&lt;script&gt;" in html


def test_unknown_arming_state_does_not_downgrade_px4_warning():
    status = pd.DataFrame({"time_s": [5.0], "arming_state": [1]})
    messages = [{"time_s": 1.0, "level": "ERROR", "text": "Sensor failure"}]
    result = anomalies.detect_flight_events({"vehicle_status": status}, load_thresholds(None), {"messages": messages})
    assert result.anomalies[0].severity == "warning"
    assert result.anomalies[0].evidence["while_armed"] is None
