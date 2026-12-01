from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import parser
from src.preprocessing import (
    align_signals,
    calculate_altitude,
    calculate_horizontal_speed,
    calculate_relative_time,
    filter_invalid_samples,
    preprocess,
)

DATA = Path(__file__).resolve().parent.parent / "data"


def _topic(name: str, timestamps_us, **fields) -> pd.DataFrame:
    df = pd.DataFrame({"timestamp": np.asarray(timestamps_us, dtype="uint64"), **fields})
    df.insert(0, "time_s", df["timestamp"].astype("int64") / 1e6)
    df.attrs["topic"] = name
    return df


# --- calculate_relative_time --------------------------------------------------


def test_relative_time_uses_earliest_sample_of_all_topics():
    topics = {
        "a": _topic("a", [5_000_000, 6_000_000]),
        "b": _topic("b", [4_500_000, 7_000_000]),
    }
    result = calculate_relative_time(topics)
    assert result["b"]["time_s"].tolist() == [0.0, 2.5]
    assert result["a"]["time_s"].tolist() == [0.5, 1.5]


def test_relative_time_custom_reference_and_no_wraparound():
    topics = {"a": _topic("a", [1_000_000, 3_000_000])}
    result = calculate_relative_time(topics, t0_us=2_000_000)
    assert result["a"]["time_s"].tolist() == [-1.0, 1.0]


def test_relative_time_does_not_modify_input():
    topics = {"a": _topic("a", [5_000_000, 6_000_000])}
    calculate_relative_time(topics)
    assert topics["a"]["time_s"].tolist() == [5.0, 6.0]


# --- calculate_altitude / calculate_horizontal_speed --------------------------


def test_altitude_is_minus_z():
    df = _topic("vehicle_local_position", [0, 1], z=[-10.0, 2.5])
    assert calculate_altitude(df).tolist() == [10.0, -2.5]


def test_horizontal_speed():
    df = _topic("vehicle_local_position", [0, 1], vx=[3.0, -6.0], vy=[4.0, 8.0])
    assert calculate_horizontal_speed(df).tolist() == [5.0, 10.0]


# --- align_signals ------------------------------------------------------------


def test_align_hold_uses_last_setpoint():
    req = _topic("sp", [0, 1_000_000, 2_000_000], z=[0.0, -10.0, -20.0])
    meas = _topic("pos", [500_000, 1_000_000, 1_500_000], z=[-1.0, -9.0, -12.0])
    out = align_signals(req, meas, ["z"])
    assert out["z_requested"].tolist() == [0.0, -10.0, -10.0]
    assert out["z_error"].tolist() == [-1.0, 1.0, -2.0]
    assert out["requested_age_s"].tolist() == [0.5, 0.0, 0.5]


def test_align_linear_interpolates():
    req = _topic("sp", [0, 1_000_000, 2_000_000], z=[0.0, -10.0, -20.0])
    meas = _topic("pos", [500_000, 1_500_000], z=[-5.0, -15.0])
    out = align_signals(req, meas, ["z"], method="linear")
    assert out["z_requested"].tolist() == [-5.0, -15.0]
    assert (out["z_error"] == 0).all()


def test_align_keeps_only_overlapping_time():
    req = _topic("sp", [1_000_000, 2_000_000], z=[0.0, 0.0])
    meas = _topic("pos", [0, 1_500_000, 3_000_000], z=[0.0, 0.0, 0.0])
    assert align_signals(req, meas, ["z"])["time_s"].tolist() == [1.5]


def test_align_stale_setpoint_is_nan_not_held():
    # Setpoints every 1 s, then a 10 s gap: measurements in the gap get no setpoint.
    req = _topic("sp", [0, 1_000_000, 2_000_000, 12_000_000], z=[1.0, 2.0, 3.0, 4.0])
    meas = _topic("pos", [2_500_000, 8_000_000], z=[0.0, 0.0])
    out = align_signals(req, meas, ["z"])
    assert out["z_requested"].iloc[0] == 3.0
    assert np.isnan(out["z_requested"].iloc[1])


def test_align_nan_setpoint_stays_nan():
    req = _topic("sp", [0, 1_000_000], z=[np.nan, np.nan])
    meas = _topic("pos", [500_000], z=[-3.0])
    out = align_signals(req, meas, ["z"])
    assert np.isnan(out["z_requested"].iloc[0])
    assert out["z_measured"].iloc[0] == -3.0


def test_align_with_different_column_names():
    req = _topic("vehicle_rates_setpoint", [0, 1_000_000], roll=[0.1, 0.2])
    meas = _topic("vehicle_angular_velocity", [500_000], **{"xyz[0]": [0.15]})
    out = align_signals(req, meas, {"roll_rate": ("roll", "xyz[0]")})
    assert out["roll_rate_requested"].iloc[0] == pytest.approx(0.1)
    assert out["roll_rate_measured"].iloc[0] == pytest.approx(0.15)


def test_align_unknown_column_raises():
    req = _topic("sp", [0, 1], z=[0.0, 0.0])
    with pytest.raises(KeyError, match="no column 'x'"):
        align_signals(req, req, ["x"])


# --- filter_invalid_samples ---------------------------------------------------


def test_filter_masks_by_px4_validity_flag_and_keeps_rows():
    df = _topic(
        "vehicle_local_position",
        [0, 1, 2],
        x=[1.0, 2.0, 3.0],
        y=[1.0, 2.0, 3.0],
        z=[-1.0, -2.0, -3.0],
        vx=[0.0, 0.0, 0.0],
        vy=[0.0, 0.0, 0.0],
        vz=[0.0, 0.0, 0.0],
        xy_valid=np.array([1, 0, 1], dtype="int8"),
        z_valid=np.ones(3, dtype="int8"),
        v_xy_valid=np.ones(3, dtype="int8"),
        v_z_valid=np.ones(3, dtype="int8"),
    )
    out = filter_invalid_samples(df)
    assert len(out) == 3
    assert np.isnan(out["x"].iloc[1]) and np.isnan(out["y"].iloc[1])
    assert out["z"].iloc[1] == -2.0  # z is still valid
    assert out["masked"].tolist() == [False, True, False]
    assert ("x", "xy_valid=0", 1) in out.attrs["masked"]
    assert df["x"].iloc[1] == 2.0  # input unchanged


def test_filter_masks_inf_unknown_and_out_of_range():
    df = _topic(
        "battery_status",
        [0, 1, 2, 3],
        voltage_v=np.array([16.0, np.inf, 250.0, 15.9], dtype="float32"),
        remaining=np.array([0.9, -1.0, 0.8, 0.7], dtype="float32"),
        discharged_mah=np.array([0.0, 1.0, 2.0, 3.0], dtype="float32"),
    )
    out = filter_invalid_samples(df)
    assert np.isnan(out["voltage_v"].iloc[1]) and np.isnan(out["voltage_v"].iloc[2])
    assert np.isnan(out["remaining"].iloc[1])
    reasons = {(c, r) for c, r, _ in out.attrs["masked"]}
    assert ("voltage_v", "inf") in reasons
    assert ("voltage_v", "out of range") in reasons
    assert ("remaining", "PX4 unknown (-1)") in reasons
    assert out["masked"].tolist() == [False, True, True, False]


def test_filter_masks_invalid_enum():
    df = _topic("vehicle_status", [0, 1], arming_state=np.array([2, 9], dtype="uint8"))
    out = filter_invalid_samples(df)
    assert out["arming_state"].iloc[0] == 2
    assert np.isnan(out["arming_state"].iloc[1])


def test_filter_keeps_inf_meaning_no_limit():
    df = _topic("vehicle_local_position", [0, 1], vxy_max=[np.inf, 5.0], hagl_max=[np.inf, np.inf])
    out = filter_invalid_samples(df)
    assert np.isinf(out["vxy_max"].iloc[0]) and np.isinf(out["hagl_max"]).all()
    assert not out["masked"].any()


def test_filter_leaves_unknown_topics_alone_except_inf():
    df = _topic("uat_custom", [0, 1], value=[1.0, np.inf])
    out = filter_invalid_samples(df)
    assert out["value"].iloc[0] == 1.0 and np.isnan(out["value"].iloc[1])


# --- real log -----------------------------------------------------------------


def test_preprocess_and_align_on_real_log():
    topics = parser.load_topics(DATA / "sample1.ulg", ["vehicle_local_position", "vehicle_local_position_setpoint"])
    clean = preprocess(topics)
    local_pos = clean["vehicle_local_position"]

    assert local_pos["time_s"].min() >= 0
    np.testing.assert_allclose(local_pos["altitude_m"], -local_pos["z"])
    np.testing.assert_allclose(local_pos["horizontal_speed_ms"], np.hypot(local_pos["vx"], local_pos["vy"]), rtol=1e-6)

    aligned = align_signals(clean["vehicle_local_position_setpoint"], local_pos, ["z", "vx"])
    assert len(aligned) > 0.9 * len(local_pos)
    assert aligned["requested_age_s"].max() <= 0.3  # setpoints at 10 Hz, max age 3 intervals
