import json
from pathlib import Path

import numpy as np
import pytest

import main
from src import anomalies as an
from src import report
from src.anomalies import Anomaly, DetectorResult

ROOT = Path(__file__).resolve().parent.parent
TH = an.DEFAULT_THRESHOLDS
METADATA = {
    "file": "test.ulg",
    "start_us": 0,
    "duration_s": 10.0,
    "hardware": "HW",
    "firmware": "v1.15.0",
    "system": "PX4",
    "utc_start": None,
    "dropouts": [],
    "messages": [],
}


def test_json_safe_converts_numpy_and_nan():
    data = report.json_safe({"a": np.float32(1.5), "b": np.nan, "c": [np.int64(3), np.inf], "d": np.bool_(True)})
    assert data == {"a": 1.5, "b": None, "c": [3, None], "d": True}
    json.dumps(data, allow_nan=False)


def test_report_without_data_or_anomalies_is_valid(tmp_path):
    results = an.run_detectors({}, {}, None, TH)
    data = report.build_report(METADATA, {}, results, [], {}, TH)

    assert data["summary"]["overall"] == "insufficient data"
    assert data["summary"]["detectors_evaluated"] == 0
    # "no anomalies" must not hide that nothing could be checked
    assert any("0 of 16 checks" in limitation for limitation in data["limitations"])

    json_path = report.write_json(data, tmp_path / "r.json")
    html_path = report.write_html(data, {}, tmp_path / "r.html")
    assert json.loads(json_path.read_text(encoding="utf-8"))["schema_version"] == report.SCHEMA_VERSION
    html = html_path.read_text(encoding="utf-8")
    assert "No warning or critical anomalies" in html
    assert "No charts" in html


def test_report_lists_anomalies_with_severity_times_and_thresholds(tmp_path):
    event = Anomaly(
        "altitude_tracking",
        "critical",
        "Altitude tracking exceeded",
        "Error above 1.0 m for 6.0 s.",
        10.0,
        16.0,
        3.5,
        1.0,
        "m",
        "vehicle_local_position",
        {"mean_error_m": np.float64(2.2)},
    )
    info = Anomaly("flight_events", "info", "Armed", "Vehicle armed.", 1.0, 1.0)
    results = [
        DetectorResult("altitude_tracking", "Altitude tracking", an.ANOMALY, "1 anomaly event(s)", [event]),
        DetectorResult("flight_events", "Flight modes and failsafes", an.PASSED, "ok", [info]),
        DetectorResult("battery", "Battery", an.UNAVAILABLE, "battery_status not logged."),
    ]
    data = report.build_report(
        METADATA,
        {"log_duration_s": 10.0, "max_altitude_m": np.nan},
        results,
        [],
        {},
        TH,
        config_path="config/thresholds.yaml",
    )

    assert data["summary"]["overall"] == "critical"
    assert data["summary"]["anomalies_by_severity"] == {"critical": 1, "warning": 0, "info": 1}
    assert data["metrics"]["max_altitude_m"]["value"] is None  # NaN -> null
    saved = data["anomalies"][1]
    assert saved["start_s"] == 10.0 and saved["threshold"] == 1.0 and saved["evidence"]["mean_error_m"] == 2.2
    assert any("Battery: not evaluated" in limitation for limitation in data["limitations"])

    html = report.write_html(data, {}, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Altitude tracking exceeded" in html and "10.00–16.00" in html
    assert "Informational events (1)" in html
    assert "unavailable" in html


def test_end_to_end_cli(tmp_path):
    html = tmp_path / "report.html"
    code = main.main(
        [
            "--input",
            str(ROOT / "data" / "sample1.ulg"),
            "--output",
            str(html),
            "--config",
            str(ROOT / "config" / "thresholds.yaml"),
            "--quiet",
        ]
    )
    assert code == 0
    data = json.loads(html.with_suffix(".json").read_text(encoding="utf-8"))
    assert set(data) >= {"metadata", "metrics", "anomalies", "detectors", "data_quality", "configuration"}
    assert data["metadata"]["firmware"] == "v1.15.0"
    assert data["metrics"]["log_duration_s"]["value"] == pytest.approx(35.7, abs=0.2)
    assert len(data["detectors"]) == 16 and all(d["status"] != "error" for d in data["detectors"])
    assert data["configuration"]["thresholds_file"].endswith("thresholds.yaml")

    page = html.read_text(encoding="utf-8")
    assert page.count('class="card chart') >= 6
    assert "Flight log analysis — sample1.ulg" in page


def test_cli_requires_input():
    with pytest.raises(SystemExit):
        main.parse_args([])
