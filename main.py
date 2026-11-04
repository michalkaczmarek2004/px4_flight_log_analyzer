"""PX4 flight log analyzer.

Workflow: parser -> validation -> preprocessing -> metrics + anomalies -> visualization -> report (HTML + JSON)

    python main.py --input data/sample.ulg --output output/report.html --config config/thresholds.yaml
"""

import argparse
import sys
from pathlib import Path

from src import anomalies, metrics, parser, preprocessing, report, validation, visualization

DEFAULT_CONFIG = Path("config/thresholds.yaml")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Analyze a PX4 .ulg flight log and write an HTML + JSON report.")
    ap.add_argument("--input", "-i", help="path to a .ulg file")
    ap.add_argument("log", nargs="?", help=argparse.SUPPRESS)  # positional form kept for compatibility
    ap.add_argument("--output", "-o", help="HTML report path (default: output/<log>_report.html); "
                                           "the JSON report is written next to it")
    ap.add_argument("--json", help="JSON report path (default: --output with .json)")
    ap.add_argument("--config", "-c", help=f"thresholds YAML (default: {DEFAULT_CONFIG} if present)")
    ap.add_argument("--topics", action="store_true", help="also list every topic and instance in the log")
    ap.add_argument("--export", metavar="TOPIC", help="also save one topic as CSV next to the report")
    ap.add_argument("--instance", type=int, default=0, help="instance of --export topic (default 0)")
    ap.add_argument("--quiet", "-q", action="store_true", help="only print where the reports were written")
    args = ap.parse_args(argv)
    args.input = args.input or args.log
    if not args.input:
        ap.error("an input log is required (--input data/sample.ulg)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log_path = Path(args.input)
    html_path = Path(args.output) if args.output else Path("output") / f"{log_path.stem}_report.html"
    json_path = Path(args.json) if args.json else html_path.with_suffix(".json")
    config_path = Path(args.config) if args.config else (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    say = (lambda *a, **k: None) if args.quiet else print

    thresholds = anomalies.load_thresholds(config_path)

    # 1. Parse: only the topics the analysis needs, unless the full topic list was requested.
    wanted = sorted(set(metrics.REQUIRED_TOPICS) | set(visualization.PLOT_TOPICS) | set(anomalies.ANOMALY_TOPICS)
                    | set(thresholds["sampling_gaps"]["topics"]) | ({args.export} if args.export else set()))
    raw, metadata = parser.load_log(log_path, None if args.topics else wanted)

    if args.topics:
        report.print_topics(parser.list_topics(raw))
        say()
    if args.export:
        df = parser.get_topic(raw, args.export, args.instance)
        csv_path = html_path.parent / f"{log_path.stem}_{parser.topic_key(args.export, args.instance)}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        say(f"Exported {args.export} instance {args.instance} ({len(df)} rows) to {csv_path}\n")

    analysed = {name: df for name, df in raw.items() if df.attrs.get("topic", name) in wanted}

    # 2. Validate the raw data (topics with field rules; setpoints use NaN for "not controlled").
    issues = validation.validate({n: df for n, df in analysed.items() if n in validation.FIELD_SPECS})
    if not args.quiet:
        report.print_validation(issues)
        print()

    # 3. Preprocess: common time axis (log start), invalid samples masked, derived signals.
    clean = preprocessing.preprocess(analysed)

    # 4a. Metrics
    metric_topics = {n: df for n, df in clean.items() if n in metrics.REQUIRED_TOPICS}
    flight_metrics = metrics.compute_metrics(metric_topics)
    sample_rates = metrics.compute_sample_rates(metric_topics)
    if not args.quiet:
        report.print_metrics(flight_metrics)
        print()

    # 4b. Anomalies
    results = anomalies.run_detectors(clean, analysed, metadata, thresholds)
    if not args.quiet:
        report.print_anomalies(results)
        print()

    # 5. Charts with anomaly intervals
    figures = visualization.create_figures(clean)
    visualization.highlight_anomalies(figures, anomalies.all_anomalies(results))

    # 6. Reports
    data = report.build_report(metadata, flight_metrics, results, issues, clean, thresholds,
                               config_path, sample_rates)
    report.write_html(data, figures, html_path)
    report.write_json(data, json_path)
    print(f"HTML report: {html_path}")
    print(f"JSON report: {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
