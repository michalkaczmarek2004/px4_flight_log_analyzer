"""Standard PX4 uORB topics (msg/*.msg, PX4 v1.12-v1.16) grouped by category.

Any topic not listed here (vendor/custom modules, renamed messages) is UNKNOWN.
"""

UNKNOWN = "UNKNOWN"

_CATEGORIES: dict[str, set[str]] = {
    "estimator": {
        "ekf2_timestamps", "ekf_gps_drift", "estimator_attitude", "estimator_baro_bias", "estimator_bias",
        "estimator_bias3d", "estimator_ev_pos_bias", "estimator_event_flags", "estimator_fusion_control",
        "estimator_global_position", "estimator_gnss_hgt_bias", "estimator_gps_status",
        "estimator_innovation_test_ratios", "estimator_innovation_variances", "estimator_innovations",
        "estimator_local_position", "estimator_odometry", "estimator_optical_flow_vel",
        "estimator_rng_hgt_bias", "estimator_selector_status", "estimator_sensor_bias", "estimator_states",
        "estimator_status", "estimator_status_flags", "estimator_visual_odometry_aligned", "estimator_wind",
        "yaw_estimator_status", "magnetometer_bias_estimate", "mag_worker_data", "hover_thrust_estimate",
        "wind", "airspeed_wind",
    },
    "sensors": {
        "sensor_accel", "sensor_accel_fifo", "sensor_baro", "sensor_combined", "sensor_correction",
        "sensor_gps", "sensor_gnss_relative", "sensor_gyro", "sensor_gyro_fft", "sensor_gyro_fifo",
        "sensor_mag", "sensor_optical_flow", "sensor_preflight_mag", "sensor_selection",
        "sensors_status_imu", "sensors_status_baro", "sensors_status_mag", "vehicle_imu",
        "vehicle_imu_status", "vehicle_magnetometer", "vehicle_air_data", "vehicle_optical_flow",
        "vehicle_gps_position", "gps_dump", "distance_sensor", "distance_sensor_mode_change_request", "differential_pressure", "airspeed",
        "airspeed_validated", "optical_flow", "rpm", "obstacle_distance", "obstacle_distance_fused",
        "fiducial_marker_pos_report", "fiducial_marker_yaw_report", "transponder_report",
    },
    "vehicle state": {
        "vehicle_attitude", "vehicle_local_position", "vehicle_global_position", "vehicle_odometry",
        "vehicle_visual_odometry", "vehicle_mocap_odometry", "vehicle_acceleration",
        "vehicle_angular_velocity", "vehicle_angular_acceleration", "vehicle_land_detected",
        "vehicle_attitude_groundtruth", "vehicle_local_position_groundtruth",
        "vehicle_global_position_groundtruth", "vehicle_angular_velocity_groundtruth",
    },
    "status": {
        "vehicle_status", "vehicle_status_flags", "commander_state", "vehicle_control_mode",
        "actuator_armed", "failsafe_flags", "failure_detector_status", "safety", "takeoff_status",
        "vtol_vehicle_status", "health_report", "arming_check_reply", "arming_check_request", "event",
        "action_request", "vehicle_command", "vehicle_command_ack", "config_overrides",
    },
    "navigation": {
        "home_position", "mission", "mission_result", "navigator_mission_item", "navigator_status",
        "position_setpoint", "position_setpoint_triplet", "geofence_result", "geofence_status",
        "rtl_time_estimate", "rtl_flight_time", "rtl_status", "follow_target", "landing_target_pose",
        "landing_target_innovations", "vehicle_roi", "orbit_status",
    },
    "control": {
        "trajectory_setpoint", "vehicle_local_position_setpoint", "vehicle_attitude_setpoint",
        "vehicle_rates_setpoint", "vehicle_thrust_setpoint", "vehicle_torque_setpoint",
        "vehicle_angular_acceleration_setpoint", "vehicle_constraints", "offboard_control_mode",
        "goto_setpoint", "rate_ctrl_status", "position_controller_status",
        "position_controller_landing_status", "tecs_status", "npfg_status", "fw_virtual_attitude_setpoint",
        "mc_virtual_attitude_setpoint", "fixed_wing_lateral_setpoint", "fixed_wing_longitudinal_setpoint",
        "lateral_control_configuration", "longitudinal_control_configuration",
        "vehicle_trajectory_waypoint", "vehicle_trajectory_waypoint_desired", "trajectory_waypoint",
        "collision_constraints", "autotune_attitude_control_status", "landing_gear",
        "gimbal_manager_set_attitude", "multirotor_motor_limits",
    },
    "actuators": {
        "actuator_controls_0", "actuator_controls_1", "actuator_controls_2", "actuator_controls_3",
        "actuator_controls_4", "actuator_controls_5", "actuator_controls_status_0", "actuator_motors",
        "actuator_servos", "actuator_outputs", "control_allocator_status", "esc_status", "esc_report",
        "test_motor", "gripper", "camera_trigger", "camera_trigger_secondary", "camera_capture",
    },
    "power": {"battery_status", "battery_info", "system_power", "power_monitor", "generator_status"},
    "rc input": {"input_rc", "manual_control_setpoint", "manual_control_switches", "rc_channels"},
    "system": {
        "cpuload", "logger_status", "parameter_update", "telemetry_status", "radio_status",
        "heater_status", "timesync_status", "px4io_status", "can_interface_status", "dronecan_node_status",
        "onboard_computer_status", "device_information", "cellular_status", "tune_control", "led_control",
    },
}

# Topic families with many members, matched by prefix.
_PREFIXES = {"estimator_aid_src_": "estimator", "debug_": "system"}

_BY_NAME = {name: category for category, names in _CATEGORIES.items() for name in names}


def category(topic: str) -> str:
    """Category of a standard PX4 topic, or UNKNOWN for anything else."""
    if topic in _BY_NAME:
        return _BY_NAME[topic]
    for prefix, cat in _PREFIXES.items():
        if topic.startswith(prefix):
            return cat
    return UNKNOWN
