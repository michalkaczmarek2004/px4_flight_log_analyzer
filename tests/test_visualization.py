from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import metrics, parser, preprocessing, visualization
from src.preprocessing import quaternion_to_euler
from src.visualization import _break_gaps, _downsample

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def clean():
    topics = parser.load_topics(DATA / "sample1.ulg", metrics.REQUIRED_TOPICS + visualization.PLOT_TOPICS)
    return preprocessing.preprocess(topics)


def _names(fig) -> list[str]:
    return [trace.name for trace in fig.data if trace.name]


# --- quaternion -> Euler ------------------------------------------------------


def _quat_df(roll, pitch, yaw) -> pd.DataFrame:
    r, p, y = np.radians([roll, pitch, yaw]) / 2
    w = np.cos(r) * np.cos(p) * np.cos(y) + np.sin(r) * np.sin(p) * np.sin(y)
    x = np.sin(r) * np.cos(p) * np.cos(y) - np.cos(r) * np.sin(p) * np.sin(y)
    yq = np.cos(r) * np.sin(p) * np.cos(y) + np.sin(r) * np.cos(p) * np.sin(y)
    z = np.cos(r) * np.cos(p) * np.sin(y) - np.sin(r) * np.sin(p) * np.cos(y)
    return pd.DataFrame({"time_s": [0.0], "q[0]": [w], "q[1]": [x], "q[2]": [yq], "q[3]": [z]})


@pytest.mark.parametrize("angles", [(0, 0, 0), (10, -20, 90), (-45, 30, -170)])
def test_quaternion_to_euler_round_trip(angles):
    result = quaternion_to_euler(_quat_df(*angles)).iloc[0]
    assert [result["roll_deg"], result["pitch_deg"], result["yaw_deg"]] == pytest.approx(list(angles), abs=1e-9)


# --- gaps and downsampling ----------------------------------------------------


def test_break_gaps_inserts_nan_in_logging_gap():
    df = pd.DataFrame({"time_s": [0.0, 0.1, 0.2, 5.0, 5.1], "v": [1.0, 1, 1, 1, 1]})
    out = _break_gaps(df)
    assert len(out) == 6
    assert out["v"].isna().sum() == 1
    assert 0.2 < out.loc[out["v"].isna(), "time_s"].iloc[0] < 5.0


def test_downsample_keeps_spikes_and_gaps():
    n = 100_000
    v = np.zeros(n)
    v[12_345] = 50.0  # single-sample spike
    v[70_000:70_010] = np.nan  # masked stretch
    df = pd.DataFrame({"time_s": np.arange(n) / 100, "v": v})
    out = _downsample(df, ["v"], max_points=1000)
    assert len(out) < 2500
    assert out["v"].max() == 50.0
    assert out["v"].isna().any()


# --- figures ------------------------------------------------------------------


def test_create_figures_on_real_log(clean):
    figures = visualization.create_figures(clean)
    assert set(figures) >= {
        "altitude",
        "velocity",
        "position",
        "battery",
        "attitude",
        "tracking_error",
        "gps_quality_sensor_gps",
        "imu_health_vehicle_imu_status",
    }


def test_altitude_plot_is_minus_z_with_setpoint(clean):
    fig = visualization.plot_altitude(clean["vehicle_local_position"], clean["vehicle_local_position_setpoint"])
    assert _names(fig) == ["Setpoint", "Measured"]  # setpoint drawn underneath
    measured = next(t for t in fig.data if t.name == "Measured")
    assert np.nanmax(measured.y) == pytest.approx(np.nanmax(-clean["vehicle_local_position"]["z"]), abs=1e-4)


def test_velocity_plot_has_horizontal_and_vertical(clean):
    fig = visualization.plot_velocity(clean["vehicle_local_position"])
    assert _names(fig) == ["Horizontal", "Vertical"]
    assert np.nanmin(fig.data[0].y) >= 0  # speed magnitude


def test_position_plot_is_top_down_equal_scale(clean):
    fig = visualization.plot_position(clean["vehicle_local_position"])
    assert fig.layout.yaxis.scaleanchor == "x"
    assert fig.layout.xaxis.title.text == "East (m)"


def test_battery_plot_uses_two_panels_not_two_axes(clean):
    fig = visualization.plot_battery(clean["battery_status"])
    assert {t.yaxis for t in fig.data} == {"y", "y2"}
    assert "yaxis2" in fig.layout and fig.layout.yaxis2.overlaying is None


def test_attitude_plot_three_panels_with_setpoint(clean):
    fig = visualization.plot_attitude(clean["vehicle_attitude"], clean["vehicle_attitude_setpoint"])
    assert {t.yaxis for t in fig.data} == {"y", "y2", "y3"}
    assert _names(fig).count("Setpoint") == 3


def test_tracking_error_has_rmse_in_titles(clean):
    fig = visualization.plot_tracking_error(clean["vehicle_local_position_setpoint"], clean["vehicle_local_position"])
    titles = [a.text for a in fig.layout.annotations]
    assert any("Horizontal error" in t and "RMSE" in t for t in titles)


def test_missing_topics_are_skipped():
    local_pos = pd.DataFrame(
        {
            "time_s": [0.0, 1.0],
            "x": [0.0, 1],
            "y": [0.0, 1],
            "z": [0.0, -1],
            "vx": [0.0, 1],
            "vy": [0.0, 1],
            "vz": [0.0, 1],
        }
    )
    figures = visualization.create_figures({"vehicle_local_position": local_pos})
    assert set(figures) == {"altitude", "velocity", "position"}


def test_highlight_anomalies_shades_relevant_charts(clean):
    from src.anomalies import Anomaly

    figures = visualization.create_figures(clean)
    before = {k: len(f.layout.shapes) for k, f in figures.items()}
    visualization.highlight_anomalies(
        figures,
        [
            Anomaly("altitude_tracking", "warning", "Altitude tracking exceeded", "", 5.0, 9.0),
            Anomaly("battery", "critical", "Battery warning CRITICAL", "", 20.0, 25.0),
            Anomaly("estimator_resets", "info", "Heading reset", "", 3.0, 3.0),  # info: not drawn
            Anomaly(
                "flight_events", "warning", "PX4 warning message", "", 1.0, 1.0, topic="logged_messages"
            ),  # not drawn
        ],
    )
    added = {k: len(f.layout.shapes) - before[k] for k, f in figures.items()}
    assert added["altitude"] >= 1 and added["tracking_error"] >= 1
    assert added["battery"] >= 1
    assert added["velocity"] == 0 and added["attitude"] == 0
    labels = [a.text for a in figures["battery"].layout.annotations]
    assert any("Battery warning CRITICAL" in text for text in labels)  # labelled, not color-only
