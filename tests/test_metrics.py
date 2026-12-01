from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import metrics, parser, preprocessing
from src.metrics import (
    calculate_altitude_stats,
    calculate_battery_stats,
    calculate_duration,
    calculate_position_error,
    calculate_sample_rate,
    calculate_speed_stats,
    calculate_vertical_speed,
)

DATA = Path(__file__).resolve().parent.parent / "data"


def _df(time_s, **fields) -> pd.DataFrame:
    return pd.DataFrame({"time_s": np.asarray(time_s, dtype=float), **fields})


# --- duration -----------------------------------------------------------------


def test_duration_spans_all_topics_and_counts_armed_time():
    topics = {
        "a": _df([1.0, 5.0]),
        "vehicle_status": _df([0.0, 2.0, 6.0, 10.0], arming_state=[1, 2, 1, 1]),
    }
    result = calculate_duration(topics)
    assert result["log_duration_s"] == 10.0
    assert result["armed_time_s"] == 4.0  # armed from t=2 until t=6


def test_duration_without_vehicle_status():
    assert calculate_duration({"a": _df([0.0, 3.0])}) == {"log_duration_s": 3.0}


# --- altitude / speed ---------------------------------------------------------


def test_altitude_stats_use_minus_z():
    result = calculate_altitude_stats(_df([0, 1, 2], z=[-2.0, -10.0, 1.0]))
    assert result == {"max_altitude_m": 10.0, "min_altitude_m": -1.0, "altitude_range_m": 11.0}


def test_speed_stats_max_and_mean_ignore_masked():
    df = _df([0, 1, 2], vx=[3.0, 6.0, np.nan], vy=[4.0, 8.0, 0.0])
    result = calculate_speed_stats(df)
    assert result["max_horizontal_speed_ms"] == 10.0
    assert result["mean_horizontal_speed_ms"] == 7.5


def test_vertical_speed_positive_up():
    result = calculate_vertical_speed(_df([0, 1, 2], vz=[-2.0, 0.0, 3.0]))  # NED: -2 = climbing
    assert result["max_climb_rate_ms"] == 2.0
    assert result["max_descent_rate_ms"] == 3.0
    assert result["mean_vertical_speed_ms"] == pytest.approx(5 / 3)


# --- battery ------------------------------------------------------------------


def test_battery_stats():
    df = _df(
        [0, 1, 2, 3],
        voltage_v=[0.0, 16.8, 15.2, 15.6],  # first sample before measurement
        remaining=[-1.0, 0.9, 0.7, 0.6],
        discharged_mah=[-1.0, 100.0, 600.0, 900.0],
    )
    result = calculate_battery_stats(df)
    assert result["voltage_min_v"] == 15.2
    assert result["voltage_drop_v"] == pytest.approx(1.6)
    assert result["battery_used_pct"] == pytest.approx(30.0)
    assert result["discharged_mah"] == 800.0


def test_battery_stats_without_current_sensor():
    df = _df([0, 1], voltage_v=[16.0, 15.9], remaining=[-1.0, -1.0], discharged_mah=[-1.0, -1.0])
    result = calculate_battery_stats(df)
    assert "discharged_mah" not in result and "battery_used_pct" not in result
    assert result["voltage_min_v"] == pytest.approx(15.9)


# --- position error -----------------------------------------------------------


def test_position_error_rmse_and_max():
    setpoint = _df([0.0, 1.0, 2.0], x=[0.0, 0.0, 0.0], y=[0.0, 0.0, 0.0], z=[-5.0, -5.0, -5.0])
    local_pos = _df([0.5, 1.5], x=[3.0, 0.0], y=[4.0, 0.0], z=[-5.0, -7.0])
    result = calculate_position_error(setpoint, local_pos)
    assert result["horizontal_max_error_m"] == 5.0
    assert result["horizontal_rmse_m"] == pytest.approx(np.sqrt((25 + 0) / 2))
    assert result["vertical_max_error_m"] == 2.0
    assert result["position_rmse_m"] == pytest.approx(np.sqrt((25 + 4) / 2))
    assert result["position_error_samples"] == 2


def test_position_error_skips_uncontrolled_axes():
    # Altitude mode: PX4 sets x/y setpoints to NaN, only z is controlled.
    setpoint = _df([0.0, 1.0, 2.0], x=[np.nan] * 3, y=[np.nan] * 3, z=[-5.0] * 3)
    local_pos = _df([0.5, 1.5], x=[100.0, 200.0], y=[0.0, 0.0], z=[-4.0, -6.0])
    result = calculate_position_error(setpoint, local_pos)
    assert np.isnan(result["horizontal_rmse_m"])
    assert result["vertical_rmse_m"] == 1.0
    assert result["position_error_samples"] == 0  # 3D error needs all axes


# --- sample rate --------------------------------------------------------------


def test_sample_rate_regular_signal():
    result = calculate_sample_rate(_df(np.arange(0, 10.01, 0.1)))
    assert result["nominal_rate_hz"] == pytest.approx(10)
    assert result["mean_rate_hz"] == pytest.approx(10)
    assert result["regularity_pct"] == 100.0
    assert result["jitter_s"] == pytest.approx(0, abs=1e-9)


def test_sample_rate_detects_gap():
    t = np.concatenate([np.arange(0, 5, 0.1), np.arange(10, 15, 0.1)])  # 5 s gap
    result = calculate_sample_rate(_df(t))
    assert result["nominal_rate_hz"] == pytest.approx(10)
    assert result["mean_rate_hz"] < 7
    assert result["max_interval_s"] == pytest.approx(5.1)
    assert result["regularity_pct"] < 100


def test_sample_rate_too_few_samples():
    assert calculate_sample_rate(_df([1.0])) == {"samples": 1.0}


# --- real log -----------------------------------------------------------------


def test_compute_metrics_on_real_log():
    topics = parser.load_topics(DATA / "sample1.ulg", metrics.REQUIRED_TOPICS)
    result = metrics.compute_metrics(preprocessing.preprocess(topics))

    assert result["log_duration_s"] == pytest.approx(35.7, abs=0.2)
    assert 0 < result["armed_time_s"] <= result["log_duration_s"]
    assert result["max_altitude_m"] >= result["min_altitude_m"]
    assert result["max_horizontal_speed_ms"] >= result["mean_horizontal_speed_ms"] > 0
    assert result["position_error_samples"] > 0
    assert result["horizontal_max_error_m"] >= result["horizontal_rmse_m"] >= 0

    rates = metrics.compute_sample_rates(preprocessing.preprocess(topics))
    assert rates.loc["vehicle_local_position", "nominal_rate_hz"] == pytest.approx(10, rel=0.1)
