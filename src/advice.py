"""Evidence-based troubleshooting suggestions, never confirmed root causes.

Counts are grouped by topic instance and symptom. Overlapping intervals are merged
for duration, so repeated samples or multiple sensors do not inflate flight time.
"""

from collections import defaultdict

KNOWLEDGE = {
    "vibration": [
        "Accelerometer vibration",
        "Unbalanced or damaged propellers, loose motor/frame mounts, resonance or vibration transmitted to the controller.",
        [
            "Inspect propellers, motor mounts and mechanical play.",
            "Check controller isolation and cables pressing against its enclosure.",
            "Compare vibration with motor speed/thrust; compare a short follow-up flight after corrective work.",
        ],
        "https://docs.px4.io/main/en/assembly/vibration_isolation",
    ],
    "clipping": [
        "IMU clipping",
        "Vibration or impacts exceeding the sensor measurement range; the counter alone cannot identify the source.",
        [
            "Check propellers and controller mounts; identify whether the active or backup IMU is affected.",
            "Compare clipping with vibration and maneuvers. Filtering cannot recover clipped measurements.",
        ],
        "https://docs.px4.io/main/en/log/flight_review",
    ],
    "tracking": [
        "Setpoint tracking",
        "Takeoff/landing transients, abrupt commands, wind, actuator limits or controller tuning.",
        [
            "Compare commanded and measured motion with the flight phase; check allocation and available thrust before adjusting PID gains."
        ],
        "https://docs.px4.io/main/en/log/flight_review",
    ],
    "gps_quality": [
        "GNSS quality",
        "Sky obstruction, multipath or radio interference.",
        [
            "Check the antenna, flight location, satellites and eph; receiver indications do not identify an interference source."
        ],
        "https://docs.px4.io/main/en/log/flight_review",
    ],
    "battery": [
        "Power supply",
        "Voltage sag under load, pack condition, connectors or measurement errors.",
        ["Check cells, connections, configured cell count and voltage/current calibration."],
        "https://docs.px4.io/main/en/log/flight_review",
    ],
    "link_loss": [
        "Control link",
        "Transmission interruption or stopped command publishing.",
        ["Check the controller application log, publishing frequency and flight mode at onset."],
        "https://docs.px4.io/main/en/flight_modes/offboard",
    ],
    "control_allocation": [
        "Control allocation",
        "Actuator limits, geometry or an unachievable command.",
        ["Compare commands with motor outputs, airframe configuration and ESC telemetry."],
        "https://docs.px4.io/main/en/msg_docs/ControlAllocatorStatus",
    ],
}


def _duration(events):
    merged = []
    for a in sorted(events, key=lambda a: a.start_s):
        if merged and a.start_s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], a.end_s)
        else:
            merged.append([a.start_s, a.end_s])
    return sum(end - start for start, end in merged)


def build_advice(results, min_repeats=3):
    """Summarize listed events; mark capped results explicitly as lower bounds."""
    groups = defaultdict(list)
    capped = {r.name for r in results if any("not listed" in n for n in r.notes)}
    for result in results:
        for event in result.anomalies:
            if event.severity not in ("warning", "critical") or event.evidence.get("summary"):
                continue
            groups[(event.detector, event.topic, event.title)].append(event)
    output = []
    for (detector, topic, title), events in groups.items():
        rule = detector
        if detector == "imu_health":
            rule = "clipping" if "clipping" in title.lower() else "vibration"
        elif detector.endswith("tracking"):
            rule = "tracking"
        label, cause, checks, source = KNOWLEDGE.get(
            rule,
            (
                title,
                "No specific cause rule is available for this symptom.",
                ["Inspect source fields and adjacent events; recurrence does not prove a particular fault."],
                "",
            ),
        )
        count = sum(int(a.evidence.get("count", 1)) if a.topic == "logged_messages" else 1 for a in events)
        repeated = count >= min_repeats
        duration = _duration(events)
        output.append(
            {
                "detector": detector,
                "topic": topic,
                "symptom": title,
                "title": label,
                "occurrences": count,
                "repeated": repeated,
                "count_is_lower_bound": detector in capped,
                "duration_s": round(duration, 3),
                "first_s": min(a.start_s for a in events),
                "last_s": max(a.end_s for a in events),
                "summary": (
                    f"Recurring symptom ({count} occurrences; recurrence threshold: {min_repeats}). "
                    "Repeated evidence warrants investigation."
                    if repeated
                    else f"Recorded {count} episode(s); check context and duration."
                ),
                "possible_causes": cause,
                "checks": checks,
                "source": source,
                "caution": "Possible causes to investigate, not a confirmed diagnosis. Duration covers the listed intervals.",
            }
        )
    return sorted(output, key=lambda x: (not x["repeated"], -x["duration_s"], x["topic"]))
