import numpy as np
import pandas as pd

from src import validation
from src.preprocessing import calculate_relative_time
from src.validation import ERROR, WARNING


def _df(name, timestamps_us, **fields):
    df = pd.DataFrame({"timestamp": np.asarray(timestamps_us, dtype="uint64"), **fields})
    df.insert(0, "time_s", df["timestamp"].astype("int64") / 1e6)
    df.attrs["topic"] = name
    return df


def _messages(issues):
    return [(i.severity, i.check, i.message) for i in issues]


def test_timestamps_backwards_repeated_zero_and_gap():
    t = [0, 1_000_000, 1_100_000, 1_100_000, 1_050_000, 1_200_000, 9_000_000]  # repeat, backwards, 7.8 s gap
    df = _df("battery_status", [0] + t[1:])
    issues = _messages(validation.validate_timestamps({"battery_status": df}))
    assert any(s == ERROR and "timestamp 0" in m for s, _, m in issues)
    assert any(s == ERROR and "backwards" in m for s, _, m in issues)
    assert any(s == WARNING and "repeated" in m for s, _, m in issues)
    assert any(s == WARNING and "gap" in m for s, _, m in issues)


def test_missing_values_and_wrong_enum():
    df = _df("vehicle_status", [0, 1, 2], arming_state=np.array([1, 2, 9], dtype="uint8"))
    issues = _messages(validation.check_missing_values({"vehicle_status": df}))
    assert any(s == ERROR and "arming_state" in m and "wrong" in m for s, _, m in issues)


def test_missing_required_topic_and_field():
    df = _df("battery_status", [0, 1], voltage_v=[16.0, 16.0])  # no remaining / discharged_mah
    issues = _messages(validation.validate_fields({"battery_status": df}))
    assert any(s == ERROR and "vehicle_local_position" not in m and "missing required" in m for s, _, m in issues)


def test_flight_events_are_not_validation_issues():
    # Battery warnings / failsafes are reported by src.anomalies, not as data-quality issues.
    df = _df(
        "vehicle_status", [1, 2, 3], arming_state=np.array([2, 2, 2], "uint8"), failsafe=np.array([0, 1, 1], "int8")
    )
    assert not [i for i in validation.validate_signal({"vehicle_status": df}) if "failsafe" in i.message]


def test_relative_time_drops_unset_timestamps_and_uses_log_start():
    df = _df("vehicle_status", [0, 2_000_000, 3_000_000])
    df.attrs["log_start_us"] = 1_000_000
    out = calculate_relative_time({"vehicle_status": df})["vehicle_status"]
    assert out["time_s"].tolist() == [1.0, 2.0]
    assert out.attrs["invalid_timestamps"] == 1
