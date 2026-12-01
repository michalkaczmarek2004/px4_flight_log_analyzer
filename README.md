# PX4 flight log analyzer

A local analyzer for PX4 `.ulg` files: data validation, flight metrics, 16 detector
groups, interactive plots and English HTML/JSON reports. Logs are processed locally
and are not uploaded. Plotly is embedded in the HTML, so the report works offline;
opening documentation links requires an internet connection.

Jump to: [Quick start](#quick-start) · [Report interpretation](#reading-the-report) ·
[Normal ranges and red boxes](#normal-ranges-and-red-boxes) ·
[All configured thresholds](#configuration-and-all-detector-thresholds) ·
[Fixed validation limits](#fixed-validation-and-processing-limits) ·
[Limitations](#assumptions-and-limitations) · [Outputs and tests](#outputs-and-development).

## Quick start

Verified with Python 3.12. Use a separate environment for the project:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py --input data/sample1.ulg --output output/report.html
```

To regenerate the reviewed flight report:

```powershell
.venv\Scripts\python main.py -i data/log_84_2026-11-5-14-31-00.ulg -o output/log84_review.html --topics
```

Open the resulting HTML in a browser. The adjacent JSON contains structured results
and the exact threshold configuration used for that run.

## Command-line options

| Option | Purpose / default |
| --- | --- |
| `--input`, `-i` | Input `.ulg` file; a positional log path also works. |
| `--output`, `-o` | HTML path; defaults to `output/<log_stem>_report.html`. |
| `--json` | JSON path; defaults to the HTML path with a `.json` extension. |
| `--config`, `-c` | Custom threshold YAML; see configuration rules below. |
| `--topics` | Load and print all topics and instances; normal analysis loads only required topics. Analysis still uses the relevant topics. |
| `--review-notes` | Explicit flight-review JSON; otherwise `<input_stem>.review.json` beside the log is loaded when present. |
| `--export TOPIC` | Also export one topic to CSV beside the HTML report. |
| `--instance` | Non-negative instance number for CSV export; default `0`. |
| `--quiet`, `-q` | Suppress routine analysis summaries; output paths are still printed. Explicit `--topics` output is still printed. |

HTML and JSON paths must differ, and neither may overwrite the input log. Output
directories are created automatically. Relative input/output paths use the terminal's
working directory. Successful report generation does not mean that the flight passed
all checks; inspect the report status and data-quality section.

## Reading the report

| Display / status | Meaning |
| --- | --- |
| Blue solid line | Measured signal. |
| Orange dashed line | Requested signal / setpoint, where available. |
| Yellow shaded interval / dotted line | Existing warning or critical detector event / point event. Severity remains in the label and event table. |
| Light green band (dotted edges) | The signal's normal range in this flight plus tolerance; data inside it is normal. |
| Red box labelled **Anomaly** | Outstanding data only: a sustained excursion outside the green band. It surrounds the affected signal on its own panel, never the entire chart. |
| `passed` | No rule violations in the fields and flight phase that could be evaluated. |
| `anomaly` | At least one warning or critical event from that detector. |
| `unavailable` | Required usable data is missing. |
| `not_applicable` | No usable samples in the relevant phase. |
| `error` | A detector failed to execute; this is an analysis failure. |
| Data-quality `ERROR` | Missing or unusable input for dependent analyses; it does not itself establish an aircraft failure. |

A warning or error does **not** automatically create a red box. Red-box findings are
stored separately and do not change detector counts or the overall severity. A signal
without an explicit range rule receives no red box. Absence of a box is not evidence
that the signal or aircraft is healthy.

The overall status prioritizes critical events, then warning events, then incomplete
analysis, then insufficient data, then no anomalies. `summary.analysis_incomplete`
flags detector execution errors or data-quality errors. Also check the evaluated
check count: an unavailable check does not necessarily set that flag.

### Expandable findings and recommendations

**Flight findings and recommendations** contains optional review notes specific to
the input log. **Troubleshooting guidance** is generated automatically from warning
and critical events. Both use collapsed English topic sections; click a heading to
reveal observations, possible causes and checks.

Automatic guidance groups events by detector, topic/instance and symptom. **Three or
more occurrences** mark a recurring symptom. This is a code default in
`src/advice.py`, not a YAML setting. Overlapping intervals are merged before totaling
duration. Counts describe listed episodes, not individual bad samples; aggregated
PX4 messages use their recorded occurrence count. Capped lists are labelled as lower
bounds. A single episode can still warrant investigation. Possible causes are
investigation prompts, not confirmed diagnoses.

Optional review-note format:

```json
{
  "file": "example.ulg",
  "start_us": 123456789,
  "sections": [
    {
      "title": "Priority: recurring vibration on both accelerometers",
      "observation": "Describe the measured evidence and timing.",
      "recommendation": "Describe the checks supported by that evidence."
    }
  ]
}
```

Replace the example filename and timestamp with `metadata.file` and
`metadata.start_us` from that log's JSON report. Both must match; mismatched notes
are rejected. Notes are supplied review text, not automatically generated diagnoses.

## Normal ranges and red boxes

Red boxes show **only outstanding data**. For each covered signal, the analyzer
calculates what is normal *in this flight* and then frames the data that falls outside it:

```text
normal range    = [p_low, p_high]   in-flight percentiles of the signal (default 2.5th–97.5th)
margin          = tolerance_fraction × max(p_high − p_low, minimum band width)
accepted range  = [p_low − margin, p_high + margin]
                  capped at ± configured limit × (1 + tolerance_fraction) where a limit exists
```

A box requires the causally median-smoothed signal to stay outside the accepted range
for at least `min_duration_s` and `min_samples`, while airborne. Invalid samples, ground
periods and gaps larger than five times the median sample interval split evidence.
One-sided signals only count excursions in the harmful direction. The accepted range is
drawn as a light green band, so the tolerance is visible on every covered panel.

| Covered signal (panel) | Side checked | Minimum band width | Configured cap (+15%) |
| --- | --- | --- | --- |
| Horizontal speed (velocity, row 1) | above | 0.5 m/s | — |
| Vertical speed, up + (velocity, row 2) | both | 0.5 m/s | — |
| Horizontal tracking error (tracking, row 1) | above | 0.5 m | `position_tracking.warning_error_m` 2.0 → 2.30 m |
| Vertical tracking error (tracking, row 2) | both | 0.3 m | `altitude_tracking.warning_error_m` 1.0 → ±1.15 m |
| Roll and pitch (attitude, rows 1–2) | both | 5° | — |
| Accelerometer vibration metric, each IMU | above | 1.0 | `imu_health.accel_vibration_warning_ms2` 4.9 → 5.635 m/s², PX4 ≥1.13 only |
| GNSS satellites used, each receiver | below | 3 | — |
| GNSS horizontal accuracy `eph`, each receiver | above | 0.5 m | `gps_quality.eph_warning_m` 5.0 → 5.75 m |

The caps exist because some flights are bad from start to finish. In log_101 the
vibration is high throughout, so a purely per-flight band would treat it as normal. On
firmware older than 1.13, vibration still gets a normal band but no m/s² cap, because
the units differ. The band and minimum widths were chosen from a survey of all logs in
`data/`; see [docs/CORPUS_SURVEY.md](docs/CORPUS_SURVEY.md) for what is common
across PX4 logs, and run `python -m scripts.survey_corpus data` to repeat it.

| `expected_ranges` setting | Default | Meaning |
| --- | --- | --- |
| `tolerance_fraction` | `0.15` | Margin as a fraction of the normal-band width, and the margin added to configured caps. |
| `normal_percentiles` | `[2.5, 97.5]` | Percentiles of in-flight data that define "normal". A narrower band (e.g. `[5, 95]`) shows more boxes. |
| `smoothing_window_s` | `0.3` s | Causal rolling-median window. |
| `min_duration_s` | `1.0` s | Minimum continuous interval outside the accepted range. |
| `min_samples` | `3` | Minimum samples in that interval. |

Limitations: data that is outside the band for more than about 2.5% of the flight
shifts the percentiles, so it becomes part of "normal". Only the configured caps catch
that case. Manoeuvres are outstanding by definition and are boxed as well. Red boxes
are independent of detector warnings and do not change severity counts. Absence of a
box does not show that the aircraft is healthy. The report's expandable **Normal
ranges and anomaly criteria** section lists every band and every boxed interval,
including direction, peak, distance beyond the limit and whether the limit came from
the band or a configured cap. For log 84 the result is one box: vertical tracking,
3.0–6.8 s, up to 1.9 m below the setpoint. See the [flight review](docs/LOG84_2026-11-05.md).

## Configuration and all detector thresholds

By default, the CLI loads [config/thresholds.yaml](config/thresholds.yaml) relative to
`main.py`, independently of the terminal's working directory. If that file is absent,
it uses [src/configuration.py](src/configuration.py) defaults. A custom `--config`
file is merged over the built-in defaults; omitted keys do not inherit later edits
to the default YAML file. The following values match the shipped YAML and built-ins.

A custom file may contain only the keys to change:

```yaml
expected_ranges:
  tolerance_fraction: 0.15
  normal_percentiles: [5, 95]
  min_duration_s: 1.5
  smoothing_window_s: 0.3
  min_samples: 3
gps_quality:
  eph_warning_m: 3.0
rate_tracking:
  warning_error_deg_s: 40.0
```

```powershell
.venv\Scripts\python main.py -i data/sample1.ulg -c config/custom.yaml --topics
.venv\Scripts\python main.py -i data/sample1.ulg --export sensor_gps --instance 0
```

In this example, the GNSS red-box cap becomes **3.45 m** because it derives from
the changed 3 m warning limit. Other warning/critical thresholds stay at their defaults.
Choose limits for the airframe, sensor configuration and mission using representative
logs; raising a threshold does not resolve the underlying condition.

Unknown keys, wrong types, non-finite numbers and invalid ranges are rejected. Numeric
settings must be positive; integer settings require integers. In particular, zero
tolerance or zero duration is currently not accepted through YAML. Fractions
`tolerance_fraction` and `critical_fraction` must be at most `1`. Warning/critical
threshold ordering is validated, including the reversed voltage relationship.
Lists must be nonempty; the battery plausibility range must contain two increasing
positive numbers. Booleans are not accepted as numeric thresholds.

### General controls, logging and input quality

| Setting | Default | Meaning |
| --- | --- | --- |
| `general.max_events_per_detector` | `50` | Listed-event cap; retain the most severe events first, then earlier events, and note omissions. Does not cap independent red-box findings. |
| `general.evaluate_in_flight_only` | `true` | Apply the flight mask to checks that use it: armed and not landed where those states are available. Logging/data-quality and some event checks still cover the recording. |
| `sampling_gaps.topics` | See list below | Monitor periodic topics and their instances, not event-driven streams by default. |
| `sampling_gaps.gap_factor` | `10` | A gap must exceed this multiple of the median sample interval. |
| `sampling_gaps.min_gap_s` | `0.5` s | It must also exceed this duration. |
| `sampling_gaps.critical_gap_s` | `2.0` s | Merged gap duration at or above this is critical. |
| `invalid_telemetry.critical_fraction` | `0.10` | Invalid-sample fraction strictly above 10% is critical. |
| `logging_dropouts.warning_duration_s` | `0.2` s | A single dropout at or above this is a warning; shorter dropouts are informational. |
| `logging_dropouts.total_warning_s` | `1.0` s | Summed dropout duration at or above this adds a warning summary. |

Default periodic topics: `vehicle_local_position`, `vehicle_attitude`, `battery_status`,
`vehicle_status`, `sensor_combined`, `estimator_status`. ULog corruption is also
reported. Sampling-gap events correlate with logger dropout timestamps using a
0.5-second margin; coincidence is evidence, not proof of cause.

### Battery

Checks inspect every logged pack with measured voltage. Summary metrics use the first
measured pack. PX4 battery warning states are reported separately from voltage rules.

| `battery` setting | Default | Meaning |
| --- | --- | --- |
| `low_cell_voltage_warning_v` | `3.3` V/cell | Smoothed voltage below this can produce a low-voltage event. |
| `low_cell_voltage_critical_v` | `3.0` V/cell | An event whose minimum is below this is critical. |
| `low_cell_voltage_min_duration_s` | `2.0` s | Minimum interval below the warning voltage. |
| `sudden_drop_per_cell_v` | `0.3` V/cell | Drop greater than this from the rolling maximum produces a warning. |
| `sudden_drop_window_s` | `2.0` s | Lookback window for the drop. |
| `smoothing_window_s` | `0.5` s | Rolling median before low-voltage and sudden-drop checks. |
| `plausible_cell_voltage_v` | `[2.5, 4.5]` V/cell | Inclusive median-voltage/cell-count plausibility range. Outside it, or without a valid cell count, per-cell checks are skipped. |

The sudden-drop rule has no additional persistence requirement. Constant voltage is
not automatically ignored. Pack warning states can still be evaluated when per-cell
voltage checks are unavailable. These voltage defaults must fit the battery chemistry
and load profile; they are not a universal battery specification.

### Tracking and estimator quality

| Setting | Default | Meaning |
| --- | --- | --- |
| `altitude_tracking.warning_error_m` | `1.0` m | Absolute vertical tracking error above this. |
| `altitude_tracking.critical_error_m` | `3.0` m | Event peak at or above this makes the event critical. |
| `altitude_tracking.min_duration_s` | `2.0` s | Minimum event duration above the warning limit. |
| `position_tracking.warning_error_m` | `2.0` m | Horizontal tracking-error magnitude above this. |
| `position_tracking.critical_error_m` | `5.0` m | Event peak at or above this makes the event critical. |
| `position_tracking.min_duration_s` | `2.0` s | Minimum event duration above the warning limit. |
| `estimator_resets.xy_jump_warning_m` | `1.0` m | Horizontal reset magnitude at or above this warns during flight. |
| `estimator_resets.z_jump_warning_m` | `0.5` m | Vertical reset magnitude at or above this warns during flight. |
| `estimator_resets.vxy_jump_warning_ms` | `1.0` m/s | Horizontal velocity reset magnitude at or above this warns during flight. |
| `estimator_resets.vz_jump_warning_ms` | `0.5` m/s | Vertical velocity reset magnitude at or above this warns during flight. |
| `estimator_resets.heading_jump_warning_deg` | `10.0` degrees | Heading reset magnitude at or above this warns during flight. |
| `estimator_quality.eph_warning_m` | `5.0` m | Local-position horizontal accuracy estimate above this. |
| `estimator_quality.epv_warning_m` | `10.0` m | Local-position vertical accuracy estimate above this. |
| `estimator_quality.test_ratio_warning` | `1.0` | Innovation test ratio above this. |
| `estimator_quality.min_duration_s` | `2.0` s | Persistence for accuracy, validity-flag and innovation-ratio checks. |
| `rate_tracking.warning_error_deg_s` | `30.0` degrees/s | Absolute roll/pitch/yaw rate-tracking error above this. |
| `rate_tracking.critical_error_deg_s` | `90.0` degrees/s | Event peak at or above this is critical. |
| `rate_tracking.min_duration_s` | `1.0` s | Minimum rate-error interval. |

Reset counters identify resets; smaller resets remain informational. Innovation checks
follow the selected EKF instance when selection data is available. An active-instance
change is also reported separately, without a numeric tolerance or duration threshold.
These are analyzer settings, not modifications to PX4 controller or failsafe parameters.

### GNSS, IMU, control allocation and links

| Setting | Default | Meaning |
| --- | --- | --- |
| `gps_quality.min_satellites` | `6` | Counts below this warn. |
| `gps_quality.eph_warning_m` | `5.0` m | Positive horizontal accuracy estimates above this warn. |
| `gps_quality.min_duration_s` | `1.0` s | Persistence for fix, satellite-count and accuracy checks. |
| `imu_health.accel_vibration_warning_ms2` | `4.9` m/s² | Vibration metric above this warns on supported firmware. |
| `imu_health.min_duration_s` | `1.0` s | Persistence for the vibration metric; clipping is checked separately. |
| `control_allocation.min_duration_s` | `1.0` s | Requested thrust or torque not allocated continuously for this long. |
| `link_loss.min_duration_s` | `1.0` s | Loss after the link was previously observed available. |
| `log_ending.max_state_age_s` | `2.0` s | Both armed and landed-state samples must be this recent at the end of the log. |
| `flight_events.report_mode_changes` | `true` | Include navigation-mode changes. |
| `flight_events.message_levels` | `[WARNING, ERROR, CRITICAL, ALERT, EMERGENCY]` | PX4 text-message levels selected for event processing. Config validation also accepts INFO and DEBUG, but these are not converted into detector events; raw messages remain in report metadata. |

PX4 text levels WARNING and ERROR map to analyzer warning events; CRITICAL, ALERT
and EMERGENCY map to critical events. Noncritical messages seen only while disarmed
are downgraded to informational events. Identical messages are grouped with an
occurrence count, so raw message counts and analyzer event counts can differ.

Additional state-based rules, without a percentage tolerance:

- GNSS fix types below `3`, or extrapolated type `8`, are flagged. Receiver jamming or
  spoofing states `2` and `3` are reported without a persistence delay; `0` is unknown.
  No universal threshold is assigned to raw `jamming_indicator`.
- Accelerometer and gyro clipping use positive counter increments. Historical starting
  counts, decreases, device changes and increments across large gaps are excluded.
  Clipping events do not require a one-second duration. All logged IMUs are inspected.
- A positive `handled_motor_failure_mask` is a critical allocator event without a
  persistence delay. An unmet allocation is not a measurement of actual motor thrust;
  individual actuator saturation alone is not treated as a failure.
- RC/GCS/Offboard absence throughout the recording is not treated as a lost previously
  available link. Offboard loss is checked in OFFBOARD (`nav_state=14`) when mode data
  is available. A rapid failsafe mode transition may escape that mode-filtered check;
  inspect message and mode chronology as well.
- An end-of-log warning requires fresh states indicating armed and not landed. It does
  not establish a crash or power failure. Failsafe activations are reported as events.

## Fixed validation and processing limits

These are implemented in Python, **not overridden by threshold YAML**. Data-quality
checks and detector checks are separate, so similar settings may exist in both.

| Check / behavior | Fixed value or rule | Location |
| --- | --- | --- |
| Timestamp gap validation | Interval greater than `max(10 × median interval, 0.5 s)` | `src/validation.py` |
| Topic coverage | Starts or ends more than `5 s` away from the log edges | `src/validation.py` |
| Timestamp before log start | More than `1 s` before the start is flagged | `src/validation.py` |
| Unset timestamp | Timestamp `0` is reported and removed during time-axis preparation | Validation / preprocessing |
| Implausible speed | 3D speed greater than `100 m/s` | `src/validation.py` |
| Unexplained position jump | 3D step greater than `50 m` without a reset-counter change | `src/validation.py` |
| Battery cell plausibility | Outside `2.5–4.5 V/cell` | `src/validation.py` |
| Remaining-charge increase | Maximum rises by more than `0.05` (5 percentage points) above its initial value | `src/validation.py` |
| Consumed-charge decrease | Step less than `-0.001 mAh` | `src/validation.py` |
| Held setpoint maximum age | `3 × median setpoint interval`; older setpoints become missing | `src/preprocessing.py` |
| Evidence gap splitting | More than `5 × median positive sample interval` in the common interval helper, unless a detector overrides it | `src/detection.py` |
| Plot gaps | More than `5 × median sample interval` breaks the line | `src/visualization.py` |
| Plot sample budget | Target `5000` rows per prepared dataset, with min/max bucketing shared between series; preserved endpoints and gap markers can exceed the target | `src/visualization.py` |
| Recurring troubleshooting symptom | At least `3` listed occurrences | `src/advice.py` |

Field-domain checks also mask invalid values before dependent calculations. These are
broad data sanity bounds, not expected flight-performance envelopes:

| Topic / fields | Accepted domain |
| --- | --- |
| Local position `x`, `y` | `[-1,000,000, 1,000,000] m` |
| Local position `z` | `[-100,000, 100,000] m` |
| Local velocity `vx`, `vy`, `vz` | `[-1000, 1000] m/s` per axis; the separate 100 m/s speed check still applies |
| Local `heading` | `[-π - 0.001, π + 0.001] rad` |
| Local `eph`, `epv` | Non-negative |
| Position/velocity validity flags, boolean fields | `0` or `1` |
| XY/Z reset counters | Integers `0–255` |
| Battery `voltage_v` | `0–100 V`; zero does not count as measured pack voltage |
| Battery `current_a` | `-50–1000 A`; `-1` means unavailable |
| Battery `remaining` | `0–1`; `-1` means unavailable |
| Battery `discharged_mah` | `0–1,000,000 mAh`; `-1` means unavailable |
| Battery `cell_count` | Integers `0–32`; per-cell checks additionally require at least one cell |
| Battery `warning` | Enum codes `0–7`; allowed code does not imply a healthy battery |
| Vehicle `arming_state` | Enum codes `0–5`; armed is `2` |
| Vehicle `nav_state` | Integers `0–31`; labels for older states may depend on firmware |

See [src/validation.py](src/validation.py) for required fields, type checks and complete
validation behavior. If every battery current sample is the unavailable sentinel,
consumed-charge measurements are also masked as unavailable.

## Assumptions and limitations

- All displayed event times are seconds from the log start, not the filename's clock
  time. Local height is `-z` relative to the EKF origin, not automatically altitude
  above the ground or takeoff point.
- Flight-filtered checks use each available arming/landing condition. If arming state
  is missing, no arming restriction is applied; if landed state is missing, armed
  ground periods can be included. With neither state, the whole log is evaluated.
  Disabling `evaluate_in_flight_only` evaluates all times for checks using that mask.
- Summary metrics and plots cover the recording, even when detectors evaluate only
  flight. Metrics and detections use full-resolution data; plot downsampling is for
  display. Reported percentages of samples are not necessarily percentages of time.
- Alignment holds the latest setpoint inside the overlapping topic time range and
  applies the age limit above. NaN setpoints mean an axis is not controlled and remain
  missing. Duplicate setpoint timestamps keep the latest value.
- Invalid measurements are masked as NaN with rows retained, apart from unset timestamps.
  PX4 validity flags invalidate their associated position/velocity fields. Infinite
  `vxy_max`, `vz_max`, `hagl_min`, `hagl_max`, `hagl_max_z` and `hagl_max_xy` mean
  no limit and are preserved. A recorded data gap is not evidence of continuous failure.
- Selective parsing can make log-end timing reflect the last selected-topic record.
  Use `--topics` when investigating an abrupt recording end. Dropout timestamps also
  depend on parsed records and are not an exact hardware-event clock.
- Missing battery telemetry means battery behavior cannot be assessed; it is not a
  confirmed battery fault. Backup sensor alarms do not prove that the controller used
  that sensor. Receiver interference indications do not identify an interference source.
- Red boxes cover only the signals in the normal-range table. Their normal bands are
  computed per flight, so long-lasting deviations without a configured cap can become
  "normal". There is no universal 15% criterion for all telemetry, and red-box counts
  are independent of warning counts. Missing fields and phase filtering affect coverage.
- Full decoding of binary PX4 events requires matching firmware metadata. The analyzer
  does not infer ESC desynchronization, bad PID gains or a specific mechanical defect
  from a single trace. Local regression logs check software behavior; they do not
  establish detection sensitivity against independently labelled faults.

## Outputs and development

JSON currently uses `schema_version: 2`. Useful fields include:

| Field | Contents |
| --- | --- |
| `summary` | Overall status, severity counts, evaluated-check count and incomplete-analysis flag |
| `anomalies` | Detector events, thresholds and evidence |
| `detectors` | Per-check statuses and limitations |
| `expected_range_anomalies` | Red-box intervals: signal/chart, direction, accepted limit, peak, exceedance and limit source |
| `normal_ranges` | Per-signal normal band, accepted range with tolerance and configured cap |
| `recommendations` | Automatic grouped troubleshooting, recurrence and duration |
| `flight_review` | Optional log-specific review-note sections |
| `data_quality` | Validation issues, masked samples and sampling information |
| `configuration.thresholds` | Exact merged configuration used for this report |
| `metadata`, `metrics`, `limitations` | Log identity, measured summaries and interpretation limits |

Run development checks from the project root:

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m scripts.verify_logs data
.venv\Scripts\python -m scripts.survey_corpus data
```

Integration tests require local `data/sample1.ulg`, `data/sample7.ulg` and
`data/sample12.ulg`; logs are not versioned. The corpus verifier exercises parsing,
preprocessing, metrics, detectors, plots and JSON serialization for every `.ulg` in
the supplied directory. It writes `output/verification/manifest.json` and JSON reports,
plus HTML for `sample1`. Its nonzero exit status indicates pipeline/detector execution
failures or an empty corpus, not simply detected flight anomalies.

Code flow: `parser` → `validation` → `preprocessing` → `metrics` / `anomalies` / `health`
→ `visualization` / `expected_ranges` → `report`. Shared interval operations are in
`detection.py`, instance selection in `telemetry.py`, configuration in `configuration.py`,
and troubleshooting rules in `advice.py`.

Further reading:

- [Expected-range implementation notes](docs/EXPECTED_RANGES.md)
- [Corpus survey: what is common in PX4 logs](docs/CORPUS_SURVEY.md)
- [Reviewed flight: log 84](docs/LOG84_2026-11-05.md)
- [Earlier audit, community issue references and verification history (Polish)](docs/ANALYSIS_REVIEW.md)
- [PX4 Flight Review documentation](https://docs.px4.io/main/en/log/flight_review)
- [PX4 vibration isolation guidance](https://docs.px4.io/main/en/assembly/vibration_isolation)
