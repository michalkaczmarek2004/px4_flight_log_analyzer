"""Exercise the complete analysis pipeline on a local corpus without uploading logs.

Run from the project root: python -m scripts.verify_logs data
Writes a compact manifest plus JSON reports; sample1 also gets an offline HTML report.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src import anomalies, metrics, parser, preprocessing, report, validation, visualization
from src.expected_ranges import draw_expected_range_boxes, evaluate_expected_ranges


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("directory", type=Path)
    args.add_argument("--output", type=Path, default=Path("output/verification"))
    options = args.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    thresholds = anomalies.load_thresholds(None)
    wanted = sorted(set(anomalies.ANOMALY_TOPICS + metrics.REQUIRED_TOPICS + visualization.PLOT_TOPICS))
    manifest = []
    for path in sorted(options.directory.glob("*.ulg"), key=lambda p: p.stat().st_size):
        started = perf_counter()
        row = {"file": path.name, "bytes": path.stat().st_size}
        try:
            raw, metadata = parser.load_log(path, wanted)
            clean = preprocessing.preprocess(raw)
            issues = validation.validate(
                {k: df for k, df in raw.items() if df.attrs["topic"] in validation.FIELD_SPECS}
            )
            values = metrics.compute_metrics(clean)
            values["log_duration_s"] = metadata["duration_s"]
            results = anomalies.run_detectors(clean, raw, metadata, thresholds)
            figures = visualization.create_figures(clean)
            visualization.highlight_anomalies(figures, anomalies.all_anomalies(results))
            normal_bands = []
            expected_deviations = evaluate_expected_ranges(clean, thresholds, metadata, normal_bands)
            draw_expected_range_boxes(figures, expected_deviations, normal_bands)
            for figure in figures.values():
                figure.to_json()  # exercise Plotly serialization on every figure
            data = report.build_report(
                metadata, values, results, issues, clean, thresholds, sample_rates=metrics.compute_sample_rates(clean)
            )
            data["expected_range_anomalies"] = expected_deviations
            data["normal_ranges"] = normal_bands
            report.write_json(data, options.output / f"{path.stem}.json")
            if path.stem == "sample1":
                report.write_html(data, figures, options.output / "sample1.html")
            row.update(
                detectors=len(results),
                charts=len(figures),
                detector_errors=[r.summary for r in results if r.status == anomalies.ERROR],
                statuses={r.name: r.status for r in results},
                events=len(data["anomalies"]),
                validation_errors=sum(i.severity == validation.ERROR for i in issues),
            )
        except Exception as exc:
            row["pipeline_error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_s"] = round(perf_counter() - started, 3)
        manifest.append(row)
        print(json.dumps(row), flush=True)
        (options.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return int(not manifest or any(row.get("pipeline_error") or row.get("detector_errors") for row in manifest))


if __name__ == "__main__":
    raise SystemExit(main())
