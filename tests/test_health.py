"""Flight scenarios and counterexamples for the additional diagnostics."""

import numpy as np
import pandas as pd
import pytest

from src.configuration import load_thresholds
from src.detection import ANOMALY, CRITICAL, NOT_APPLICABLE, PASSED, UNAVAILABLE
from src.health import (
    detect_control_allocation,
    detect_estimator_switches,
    detect_gps_quality,
    detect_imu_health,
    detect_link_loss,
    detect_log_ending,
    detect_rate_tracking,
)

TH = load_thresholds(None)


def frame(topic, t=None, instance=0, **fields):
    t = np.arange(0, 6, 0.1) if t is None else np.asarray(t, dtype=float)
    df = pd.DataFrame({"time_s": t, **fields})
    df.attrs.update(topic=topic, instance=instance)
    return df


def flight(**extra):
    return {
        "vehicle_status": frame("vehicle_status", arming_state=2),
        "vehicle_land_detected": frame("vehicle_land_detected", landed=0),
        **extra,
    }


def test_gps_quality_detects_loss_and_receiver_indications():
    t = np.arange(0, 6, 0.1)
    df = frame(
        "sensor_gps",
        fix_type=np.where(t > 2, 2, 6),
        satellites_used=np.where(t > 2, 3, 16),
        eph=np.where(t > 2, 8.0, 0.5),
        jamming_state=np.where(t > 2, 3, 1),
        spoofing_state=2,
    )
    result = detect_gps_quality(flight(sensor_gps=df), TH)
    assert result.status == ANOMALY
    assert len({a.evidence["field"] for a in result.anomalies}) == 5


def test_gps_unknown_states_and_nan_are_unavailable():
    assert (
        detect_gps_quality(flight(sensor_gps=frame("sensor_gps", jamming_state=0, eph=np.nan)), TH).status
        == UNAVAILABLE
    )


def test_gps_ignores_ground_and_brief_accuracy_spikes():
    t = np.arange(0, 6, 0.1)
    df = frame("sensor_gps", eph=np.where(t < 0.4, 50, 0.5))
    assert detect_gps_quality(flight(sensor_gps=df), TH).status == PASSED
    topics = flight(sensor_gps=frame("sensor_gps", fix_type=1))
    topics["vehicle_land_detected"]["landed"] = 1
    assert detect_gps_quality(topics, TH).status == NOT_APPLICABLE


def test_gps_fallback_does_not_duplicate_raw_receiver_alarms():
    df = frame("sensor_gps", fix_type=1)
    result = detect_gps_quality(
        flight(sensor_gps=df, vehicle_gps_position=frame("vehicle_gps_position", fix_type=1)), TH
    )
    assert len(result.anomalies) == 1
    assert (
        detect_gps_quality(flight(vehicle_gps_position=frame("vehicle_gps_position", fix_type=1)), TH).status == ANOMALY
    )


def test_imu_clipping_uses_increments_not_initial_total_and_ignores_restart():
    t = np.arange(0, 6, 0.1)
    counts = np.where(t < 2, 100, np.where(t < 4, 103, 0))
    df = frame("vehicle_imu_status", **{"accel_clipping[0]": counts})
    result = detect_imu_health(flight(vehicle_imu_status=df), TH)
    assert len(result.anomalies) == 1
    assert result.anomalies[0].start_s == 2
    assert result.anomalies[0].measured == 3
    df["accel_clipping[0]"] = 100
    assert detect_imu_health(flight(vehicle_imu_status=df), TH).status == PASSED


def test_imu_device_change_and_ground_clipping_are_not_flight_alarms():
    t = np.arange(0, 6, 0.1)
    df = frame(
        "vehicle_imu_status",
        accel_device_id=np.where(t < 3, 123, 456),
        **{"accel_clipping[0]": np.where(t < 3, 0, 100)},
    )
    assert detect_imu_health(flight(vehicle_imu_status=df), TH).status == PASSED


@pytest.mark.parametrize("version,expected", [("v1.12.3", UNAVAILABLE), ("unknown", UNAVAILABLE), ("v1.13.0", ANOMALY)])
def test_vibration_units_depend_on_firmware(version, expected):
    df = frame("vehicle_imu_status", accel_vibration_metric=6.0)
    assert detect_imu_health(flight(vehicle_imu_status=df), TH, {"firmware": version}).status == expected


def test_saturation_does_not_imply_failed_allocation():
    df = frame(
        "control_allocator_status",
        thrust_setpoint_achieved=1,
        torque_setpoint_achieved=1,
        **{"actuator_saturation[0]": 2},
    )
    assert detect_control_allocation(flight(control_allocator_status=df), TH).status == PASSED
    df["thrust_setpoint_achieved"] = 0
    assert detect_control_allocation(flight(control_allocator_status=df), TH).status == ANOMALY
    df["handled_motor_failure_mask"] = 4
    assert any(
        a.severity == CRITICAL for a in detect_control_allocation(flight(control_allocator_status=df), TH).anomalies
    )


def test_allocator_missing_flags_cannot_pass():
    assert (
        detect_control_allocation(flight(control_allocator_status=frame("control_allocator_status")), TH).status
        == UNAVAILABLE
    )


def test_estimator_switches_ignore_initial_selection_and_nan():
    df = frame("estimator_selector_status", t=[0, 1, 2, 3, 4, 5], primary_instance=[2, 2, 1, np.nan, 1, 1])
    result = detect_estimator_switches(flight(estimator_selector_status=df), TH)
    assert len(result.anomalies) == 1 and result.anomalies[0].start_s == 2


def test_link_loss_requires_observed_availability_and_deduplicates_versions():
    t = np.arange(0, 6, 0.1)
    topics = flight(
        failsafe_flags=frame(
            "failsafe_flags", offboard_control_signal_lost=1, manual_control_signal_lost=np.where(t < 2, 0, 1)
        )
    )
    topics["vehicle_status"]["rc_signal_lost"] = np.where(t < 2, 0, 1)
    result = detect_link_loss(topics, TH)
    assert len(result.anomalies) == 1
    assert result.anomalies[0].title == "RC link lost"


def test_recording_end_requires_fresh_flight_states():
    assert detect_log_ending(flight(), TH, {"duration_s": 6}).status == ANOMALY
    assert detect_log_ending(flight(), TH, {"duration_s": 60}).status == UNAVAILABLE
    topics = flight()
    topics["vehicle_land_detected"]["landed"] = 1
    assert detect_log_ending(topics, TH, {"duration_s": 6}).status == PASSED
    del topics["vehicle_land_detected"]
    assert detect_log_ending(topics, TH, {"duration_s": 6}).status == UNAVAILABLE


def test_rate_tracking_converts_units_and_ignores_uncontrolled_axes():
    topics = flight(
        vehicle_rates_setpoint=frame("vehicle_rates_setpoint", roll=0.0, yaw=np.nan),
        vehicle_angular_velocity=frame("vehicle_angular_velocity", **{"xyz[0]": 2.0, "xyz[2]": 3.0}),
    )
    result = detect_rate_tracking(topics, TH)
    assert len(result.anomalies) == 1
    assert result.anomalies[0].severity == CRITICAL
    assert result.anomalies[0].measured == pytest.approx(np.degrees(2), abs=1e-4)


def test_gaps_do_not_turn_short_gps_failures_into_persistent_alarm():
    t = [0, 0.1, 0.2, 5, 5.1, 5.2]
    result = detect_gps_quality(flight(sensor_gps=frame("sensor_gps", t=t, fix_type=1)), TH)
    assert not result.anomalies
