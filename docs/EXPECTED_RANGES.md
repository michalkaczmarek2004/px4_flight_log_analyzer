# Normal ranges and red boxes

Reports use English throughout. Flight-specific findings and automatic troubleshooting
guidance are collapsed by default; select a topic to reveal the evidence and checks.

Yellow intervals show existing detector events. Light green bands show what is normal
for a signal **in this flight**, including the tolerance. Red rectangles labelled
**Anomaly** frame only the outstanding data: sustained values outside the green band.
An error message or warning does not create a red box. Boxes enclose the affected signal
and time interval on its own subplot. For example, vertical tracking deviations appear
only on the vertical error panel.

## How a normal range is calculated (`src/expected_ranges.py`)

1. Take the signal's in-flight samples (armed and not landed, finite values only).
2. Normal range = their `normal_percentiles` (default 2.5th and 97.5th).
3. Tolerance margin = `tolerance_fraction` (default 15%) × band width. The width is
   never less than the signal's minimum width, so constant signals don't flag noise.
4. Accepted range = normal range ± margin, on the side(s) checked for that signal.
5. Where a configured engineering limit exists, the accepted range is capped at
   limit × (1 + tolerance). This means a flight that is bad throughout cannot define
   its own normal.
6. Smooth with a causal rolling median (0.3 s). Box any interval that stays outside the
   accepted range for ≥ 1 s and ≥ 3 samples. Gaps, invalid samples and ground periods
   break intervals.

Fewer than 20 in-flight samples: no normal range; only the configured cap applies, if any.

| Signal | Side | Minimum width | Cap |
| --- | --- | --- | --- |
| Horizontal / vertical speed | above / both | 0.5 m/s | — |
| Horizontal / vertical tracking error | above / both | 0.5 / 0.3 m | 2.30 m / ±1.15 m |
| Roll, pitch | both | 5° | — |
| Accelerometer vibration metric, each IMU | above | 1.0 | 5.635 m/s², PX4 1.13+ only |
| GNSS satellites used | below | 3 | — |
| GNSS `eph` | above | 0.5 m | 5.75 m |

Caps derive from `position_tracking.warning_error_m`, `altitude_tracking.warning_error_m`,
`imu_health.accel_vibration_warning_ms2` and `gps_quality.eph_warning_m`. They are
configurable engineering defaults, not universal PX4 safety limits.
[PX4 Flight Review](https://docs.px4.io/main/en/log/flight_review) explains how to
interpret the signals.

## Choices and limitations

- The minimum widths and the default percentiles come from the corpus survey in
  [CORPUS_SURVEY.md](CORPUS_SURVEY.md). Across the 19 logs, 2.5–97.5 gave 52 boxes
  and 5–95 gave 87. The wider band keeps the clear excursions.
- Anything outside the band for more than about 2.5% of the in-flight time shifts the
  percentiles and becomes "normal". Only the caps catch whole-flight problems.
- Deliberate manoeuvres, such as a fast climb or a hard bank, are outstanding by
  definition and get boxed. Read the boxes together with the flight mode chronology.
- Absence of a box is not evidence of a healthy aircraft.

The report's **Normal ranges and anomaly criteria** section lists each band (normal
range, accepted range, cap) and each boxed interval (direction, accepted limit, peak,
exceedance and whether the band or a cap set the limit). JSON contains the same data
in `normal_ranges` and `expected_range_anomalies`.
