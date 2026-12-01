"""Survey a directory of PX4 logs: what is common, and what "normal" looks like per signal.

Run from the project root: python -m scripts.survey_corpus data
Prints topic prevalence and per-log in-flight percentiles (p1, p5, p50, p95, p99, max)
of the signals covered by the normal-range check, and writes the same as JSON.
Used to choose the per-signal minimum band widths in src/expected_ranges.py;
see docs/CORPUS_SURVEY.md for the interpretation.
"""

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src import anomalies, parser, preprocessing
from src.detection import flight_mask
from src.expected_ranges import _signals

PERCENTILES = [1, 5, 50, 95, 99]


def survey(path: Path, thresholds: dict) -> dict:
    raw, metadata = parser.load_log(path)
    clean = preprocessing.preprocess(raw)
    row = {
        "file": path.name,
        "firmware": metadata["firmware"],
        "hardware": metadata["hardware"],
        "duration_s": round(metadata["duration_s"], 1),
        "topics": sorted({df.attrs["topic"] for df in raw.values()}),
        "signals": {},
    }
    for signal in _signals(clean, thresholds, metadata):
        airborne, _ = flight_mask(signal.t, clean, thresholds)
        values = signal.values[airborne & np.isfinite(signal.values)]
        if len(values) > 20:
            stats = np.r_[np.percentile(values, PERCENTILES), values.max()]
            row["signals"][f"{signal.chart}:{signal.field}"] = [round(float(v), 3) for v in stats]
    return row


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("directory", type=Path)
    args.add_argument("--output", type=Path, default=Path("output/corpus_survey.json"))
    args.add_argument("--max-mb", type=float, default=60, help="skip larger logs (default 60 MB)")
    options = args.parse_args()
    warnings.filterwarnings("ignore")
    thresholds = anomalies.load_thresholds(None)
    rows = []
    for path in sorted(options.directory.glob("*.ulg"), key=lambda p: p.stat().st_size):
        if path.stat().st_size > options.max_mb * 1e6:
            print(f"skipped {path.name} (> {options.max_mb} MB)")
            continue
        try:
            rows.append(survey(path, thresholds))
            print(f"{path.name}: {rows[-1]['firmware']} {rows[-1]['hardware']} {rows[-1]['duration_s']} s", flush=True)
        except Exception as exc:  # one broken log must not stop the survey
            print(f"{path.name}: {type(exc).__name__}: {exc}")
    if not rows:
        return 1
    prevalence = Counter(topic for row in rows for topic in row["topics"])
    print(f"\nTopics in all {len(rows)} logs:", ", ".join(sorted(t for t, n in prevalence.items() if n == len(rows))))
    by_signal = defaultdict(list)
    for row in rows:
        for key, stats in row["signals"].items():
            by_signal[key.split(":", 1)[1]].append((row["file"], stats))
    for field, entries in sorted(by_signal.items()):
        print(f"\n{field} (p1, p5, p50, p95, p99, max)")
        for name, stats in entries:
            print(f"  {name[:28]:28} {stats}")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    summary = {"logs": rows, "topic_prevalence": dict(prevalence.most_common())}
    options.output.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nWritten: {options.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
