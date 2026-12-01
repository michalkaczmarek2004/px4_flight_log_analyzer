# Corpus survey: what is common in the PX4 logs in `data/`

Survey date: 2026-11-05. Reproduce with `python -m scripts.survey_corpus data`
(writes `output/corpus_survey.json`). All values are **in-flight** samples, meaning
armed and not landed, using the same flight mask as the detectors. Percentiles are per log.

## Corpus

19 logs analysed. `sample4.ulg` (179 MB) is skipped by default; pass `--max-mb 200` to include it.

| Group | Logs | Firmware / board |
| --- | --- | --- |
| Own V6C quad, June | log_100–103 | v1.16.0, PX4_FMU_V6C, 16–33 s |
| Own V6C quad, November | log_82–85 | v1.17.0, PX4_FMU_V6C, 12–54 s |
| Public samples | sample1, 2, 5, 6, 7, 8, 9, 11, 12 | v1.13–v1.17 plus forks (v2.1.0-dev, v6.9.4-rc), FMU v3/v5/v6X, UAT_Q100 |
| Simulation | sample3, sample10 | PX4_SITL |

## Topics present in every log

`actuator_armed`, `cpuload`, `home_position`, `sensor_combined`, `sensors_status_imu`,
`telemetry_status`, `trajectory_setpoint`, `vehicle_angular_velocity`, `vehicle_attitude`,
`vehicle_constraints`, `vehicle_control_mode`, `vehicle_imu`, `vehicle_imu_status`,
`vehicle_land_detected`, `vehicle_local_position`, `vehicle_status`.

Present in at least 80% of logs: the estimator topics (`estimator_status`, `_flags`, `_innovations`,
`_innovation_test_ratios`, `_states`, `_sensor_bias`), `actuator_motors/outputs`,
`control_allocator_status`, `sensor_gps`, `vehicle_gps_position`, `sensor_baro`, `sensor_mag`,
`vehicle_attitude_setpoint`, `vehicle_rates_setpoint`, `vehicle_local_position_setpoint`,
`failsafe_flags`, `failure_detector_status`, `event` and `vehicle_command`. So the
normal-range check uses topics that almost every log has: local position, attitude,
IMU status and GNSS.

## What "normal" looks like

| Signal | Typical healthy flight (p50 / p95) | Outliers seen in the corpus |
| --- | --- | --- |
| Accel vibration metric (PX4 ≥1.13) | real multicopters: 2–5 / 4.5–6.8 m/s²; SITL and large airframes: ~0.01–0.5 | log_101: p50 **12.5**, max 38 m/s² for the whole flight; sample5 p95 8.4 |
| Local `eph` / `epv` | 0.01–0.5 m, nearly constant | sample8 up to **127 m** (GNSS loss); sample12 spike to 14 m |
| GNSS satellites | 16–32 on real receivers; SITL constant 10 | sample8 alternating between 0 and 47 |
| EKF innovation test ratios (pos/vel/hgt) | p95 < 0.3 | above 1 (measurement rejected) in log_101, log_103 and sample8 (pos ratio up to 16) |
| Horizontal tracking error | p95 < 1 m | log_100 (3.4 m), log_101 (8.7 m p99), log_103 (25 m), sample8 (103 m p99) |
| Vertical tracking error | ±0.4 m | log_100–103: up to 4–17 m below setpoint; log_84: 1.9 m below |
| Body-rate tracking error | p95 4–25 °/s | log_100, 101, 103, sample5 and sample8 reach hundreds of °/s |
| Motor output (normalized) | hover 0.43–0.58 | saturates at 1.0 for over 5% of flight in log_100, 101 and 103, and in sample5 |
| CPU load | 0.2–0.65 | sample7 at 0.92 throughout |
| Cell voltage under load | 3.5–3.95 V | sample7 at 64–74 "V/cell" (cell count configured wrong); sample10 constant 4.05 V (SITL) |
| Battery current | 2–40 A | constant 10.0 A in sample5, 6, 9 and 12 (simulated or placeholder sensor) |

## Conclusions used by the analyzer

1. **Absolute levels are not comparable between vehicles.** Vibration differs by about 500×
   between airframes, and speed by 100×. A single fixed range would either flag every
   real drone or miss everything in SITL. The red-box check therefore derives each
   signal's normal band from the flight itself (2.5th–97.5th percentile + tolerance).
2. **Some flights are bad from start to finish.** In log_101 the vibration, tracking and
   test ratios are high throughout, so a per-flight band would learn the bad state as
   "normal". The configured engineering limits (tracking, vibration, eph) still cap the
   band for that reason.
3. **Many signals are near-constant**, for example eph in SITL or a fixed satellite count.
   A minimum band width per signal (speed 0.5 m/s, tracking 0.3–0.5 m, attitude 5°,
   vibration 1 m/s², eph 0.5 m, satellites 3) prevents flagging quantization noise.
4. **The June V6C logs (100–103) share one pattern**: motor saturation, large rate
   errors, vertical tracking well below setpoint, and very high vibration in 101.
   This points to a vehicle or tuning problem rather than isolated events. The November
   logs (82–85) are much cleaner.
5. Telemetry placeholders are common: constant 10 A current, satellite count fixed at
   10 and eph fixed at 0.05/0.9/1.0 m. Their bands are therefore flat, and a flat band
   means "no information", not "healthy".

With the default settings the corpus produces 0–5 red boxes per short flight. Long
manoeuvring flights produce more: sample12 has 14 and sample7 has 7.
