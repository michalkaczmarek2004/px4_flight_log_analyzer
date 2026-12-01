"""Shared topic-instance selection; never infer instances from ambiguous key suffixes."""

from collections.abc import Iterator

import pandas as pd


def instances(topics: dict[str, pd.DataFrame], topic: str) -> Iterator[tuple[str, pd.DataFrame]]:
    matches = [(key, df) for key, df in topics.items() if df.attrs.get("topic", key) == topic and not df.empty]
    yield from sorted(matches, key=lambda item: (item[1].attrs.get("instance", 0), item[0]))


def batteries(topics: dict[str, pd.DataFrame]) -> Iterator[tuple[str, pd.DataFrame]]:
    for key, df in instances(topics, "battery_status"):
        if "voltage_v" in df and (df["voltage_v"] > 0).any():
            yield key, df


def primary_battery(topics: dict[str, pd.DataFrame]) -> tuple[str, pd.DataFrame] | None:
    """First measured pack, shared by summary metrics; detectors inspect every pack."""
    return next(batteries(topics), None)
