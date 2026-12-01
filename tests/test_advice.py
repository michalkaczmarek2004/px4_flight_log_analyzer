import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.advice import build_advice
from src.detection import Anomaly, DetectorResult
from src.configuration import load_thresholds
from src.health import detect_link_loss
from src.visualization import highlight_anomalies


def test_recurrence_separates_instances_and_merges_overlaps():
    events = [
        Anomaly("imu_health", "warning", "High accelerometer vibration", "", a, b, topic=topic)
        for a, b, topic in [(0, 2, "imu0"), (1, 3, "imu0"), (4, 5, "imu0"), (0, 2, "imu1")]
    ]
    advice = build_advice([DetectorResult("imu_health", "IMU", "anomaly", "", events)])
    assert advice[0]["repeated"] and advice[0]["occurrences"] == 3
    assert advice[0]["duration_s"] == 4
    assert not advice[1]["repeated"]


def test_info_is_not_advice_and_capped_events_are_lower_bounds():
    events = [
        Anomaly("flight_events", "warning", "PX4 warning", "", 1, 1, topic="logged_messages", evidence={"count": 5}),
        Anomaly("flight_events", "info", "Armed", "", 0, 0),
    ]
    advice = build_advice(
        [DetectorResult("flight_events", "Events", "anomaly", "", events, ["20 further event(s) not listed"])]
    )
    assert len(advice) == 1 and advice[0]["occurrences"] == 5
    assert advice[0]["count_is_lower_bound"]


def test_offboard_stream_stopping_after_landing_command_is_not_loss_in_offboard():
    t = np.arange(0, 8, 0.1)
    status = pd.DataFrame({"time_s": t, "arming_state": 2, "nav_state": np.where(t < 3, 14, 18)})
    flags = pd.DataFrame({"time_s": t, "offboard_control_signal_lost": (t >= 4).astype(int)})
    topics = {"vehicle_status": status, "failsafe_flags": flags}
    assert not detect_link_loss(topics, load_thresholds(None)).anomalies
    status["nav_state"] = 14
    assert detect_link_loss(topics, load_thresholds(None)).anomalies


def test_legacy_events_only_add_yellow_intervals():
    figures = {k: go.Figure(go.Scatter(x=[0, 5], y=[0, 1])) for k in ("altitude", "battery")}
    highlight_anomalies(figures, [Anomaly("altitude_tracking", "warning", "Error", "", 1, 3)])
    assert all(s.line.color != "#d03b3b" for s in figures["altitude"].layout.shapes)
    assert figures["altitude"].layout.shapes[0].fillcolor == "#fab219"
    assert not figures["battery"].layout.shapes
