from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyulog import ULog

from src import parser
from src.px4_topics import UNKNOWN, category

DATA = Path(__file__).resolve().parent.parent / "data"
SAMPLE_MULTI = DATA / "sample1.ulg"  # 3 EKF instances (estimator_* with instance 0, 1, 2)
SAMPLE_VENDOR = DATA / "sample7.ulg"  # contains non-PX4 'uat_*' / 'fmu_*' topics


@pytest.fixture(scope="module")
def ulog():
    return ULog(str(SAMPLE_MULTI))


@pytest.fixture(scope="module")
def topics():
    return parser.load_topics(SAMPLE_MULTI)


@pytest.fixture(scope="module")
def summary(topics):
    return parser.list_topics(topics)


# --- all topics and instances -------------------------------------------------


def test_every_topic_instance_is_loaded(ulog, topics):
    expected = {(d.name, d.multi_id) for d in ulog.data_list}
    loaded = {(df.attrs["topic"], df.attrs["instance"]) for df in topics.values()}
    assert loaded == expected


def test_list_topics_has_one_row_per_instance(ulog, summary):
    assert len(summary) == len(ulog.data_list)
    assert not summary.duplicated(["topic", "instance"]).any()


def test_list_topics_shows_all_instances(summary):
    instances = summary.loc[summary["topic"] == "estimator_status", "instance"].tolist()
    assert instances == [0, 1, 2]


# --- topic as DataFrame -------------------------------------------------------


def test_get_topic_returns_dataframe_with_fields(ulog, topics):
    df = parser.get_topic(topics, "vehicle_local_position")
    source = ulog.get_dataset("vehicle_local_position").data

    assert isinstance(df, pd.DataFrame)
    assert len(df) == len(source["timestamp"])
    for field in ("x", "y", "z", "vx", "vy", "vz"):
        np.testing.assert_array_equal(df[field].to_numpy(), source[field])


def test_get_topic_by_instance(ulog, topics):
    df = parser.get_topic(topics, "estimator_status", instance=2)
    source = ulog.get_dataset("estimator_status", multi_instance=2).data
    assert df.attrs["instance"] == 2
    np.testing.assert_array_equal(df["timestamp"].to_numpy(), source["timestamp"])


def test_get_topic_missing_instance_lists_available(topics):
    with pytest.raises(KeyError, match=r"available instances: \[0, 1, 2\]"):
        parser.get_topic(topics, "estimator_status", instance=5)


def test_get_topic_not_in_log(topics):
    with pytest.raises(KeyError, match="not found"):
        parser.get_topic(topics, "no_such_topic")


# --- time in seconds ----------------------------------------------------------


def test_time_s_is_seconds_since_log_start(ulog, topics):
    df = parser.get_topic(topics, "vehicle_status")
    expected = (df["timestamp"].astype("int64") - ulog.start_timestamp) / 1e6
    np.testing.assert_allclose(df["time_s"], expected)
    assert df.columns[0] == "time_s"


def test_time_s_does_not_wrap_before_log_start(topics):
    # Some samples are logged a few ms before start_timestamp; uint64 math would wrap to ~1.8e13 s.
    for df in topics.values():
        assert df["time_s"].abs().max() < 1e6


def test_list_topics_time_columns(ulog, summary):
    log_duration = (ulog.last_timestamp - ulog.start_timestamp) / 1e6
    assert (summary["end_s"] <= log_duration + 1e-6).all()
    assert np.allclose(summary["duration_s"], summary["end_s"] - summary["start_s"])

    row = summary[(summary["topic"] == "vehicle_local_position") & (summary["instance"] == 0)].iloc[0]
    assert row["rate_hz"] == pytest.approx(10, rel=0.1)  # logged at ~10 Hz


# --- UNKNOWN topics -----------------------------------------------------------


def test_category_of_standard_and_unknown_topics():
    assert category("vehicle_local_position") == "vehicle state"
    assert category("battery_status") == "power"
    assert category("estimator_aid_src_gnss_pos") == "estimator"
    assert category("uat_battery_info") == UNKNOWN
    assert category("fmu_sa_fsm") == UNKNOWN


def test_list_topics_marks_non_px4_topics_unknown():
    topics = parser.load_topics(SAMPLE_VENDOR, ["uat_battery_info", "fmu_sa_fsm", "vehicle_status"])
    summary = parser.list_topics(topics).set_index("topic")["category"]
    assert summary["uat_battery_info"] == UNKNOWN
    assert summary["fmu_sa_fsm"] == UNKNOWN
    assert summary["vehicle_status"] == "status"


def test_all_standard_topics_in_sample_are_known(summary):
    # sample1 is a stock PX4 v1.15 log; every topic in it should be recognised.
    assert summary.loc[summary["category"] == UNKNOWN, "topic"].tolist() == []
