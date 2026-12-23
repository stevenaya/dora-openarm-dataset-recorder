# Copyright 2026 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""State inputs: where each is written, and that a table holds what arrived."""

import gc
import pathlib
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import dora_openarm_dataset_recorder.main as recorder
from dora_openarm_dataset_recorder.main import DatasetWriter, Episode, state_output
from dora_openarm_dataset_recorder.table_spool import TableSpool


class FakeNode:
    def __init__(self, events, inputs=()):
        self.events = iter(events)
        self.inputs = {name: "source/output" for name in inputs}

    def next(self, timeout=None):
        return next(self.events, None)

    def dataflow_descriptor(self):
        return {"nodes": []}

    def node_config(self):
        return {"inputs": self.inputs}


@pytest.fixture
def run_events(monkeypatch, tmp_path):
    def run(events, inputs=()):
        monkeypatch.setenv("RECORDER_DATASET_DIR", str(tmp_path / "dataset"))
        monkeypatch.setattr(recorder.dora, "Node", lambda: FakeNode(events, inputs))
        recorder.main([])
        return tmp_path / "dataset" / "episodes"

    return run


def command(name):
    return {
        "type": "INPUT",
        "id": "command",
        "value": pa.array([name]),
        "metadata": {},
    }


def message(input_id, value, **metadata):
    return {"type": "INPUT", "id": input_id, "value": value, "metadata": metadata}


@pytest.mark.parametrize(
    ("input_id", "expected"),
    [
        # The arms keep the place they had before the rule.
        ("arm_right_action", ("action/arms/right/state.parquet", "qpos")),
        ("arm_left_observation", ("obs/arms/left/state.parquet", "qpos")),
        # <name>_<sub_name>_<kind> -> <kind>/<name>/<sub_name>.parquet
        ("lifter_elevation_action", ("action/lifter/elevation.parquet", "value")),
        ("lifter_elevation_observation", ("obs/lifter/elevation.parquet", "value")),
        # Everything between the name and the kind is the sub name.
        ("hand_left_thumb_action", ("action/hand/left_thumb.parquet", "value")),
        # No sub name, no kind, or neither.
        ("elevation_action", None),
        ("arm_right_state", None),
        ("command", None),
    ],
)
def test_where_a_state_input_is_written(input_id, expected):
    output = state_output(input_id)
    if expected is None:
        assert output is None
    else:
        assert output == (pathlib.Path(expected[0]), expected[1])


def test_an_input_that_would_not_be_recorded_stops_the_recorder(run_events):
    with pytest.raises(SystemExit, match="does not record: elevation_action, extra"):
        run_events(
            [],
            inputs=[
                "command",
                "ker_metadata",
                "camera_head",
                "table_requests",
                "arm_right_action",
                "lifter_elevation_action",
                "elevation_action",
                "extra",
            ],
        )


def test_a_table_holds_every_field_and_every_metadata_entry(run_events):
    state = pa.array(
        [
            {
                "qpos": [0.25, 0.5],
                "tmos": [31, 32],
                "motor_status": ["ENABLED", "ENABLED"],
                "bus": {"carrier": True, "bus_off": 0},
            }
        ],
        type=pa.struct(
            [
                ("qpos", pa.list_(pa.float32())),
                ("tmos", pa.list_(pa.int32())),
                ("motor_status", pa.list_(pa.string())),
                ("bus", pa.struct([("carrier", pa.bool_()), ("bus_off", pa.int64())])),
            ]
        ),
    )
    target = pa.array([{"qpos": [0.25, 0.5]}])
    events = [
        command("start"),
        message("arm_right_observation", state, timestamp=10, start_epoch=3),
        message("arm_right_action", target, timestamp=11, chunk_id="a"),
        message(
            "arm_right_action",
            target,
            timestamp=12,
            chunk_id="b",
            blended_chunk_id="a",
            row_timestamps_ns=[12, 13],
        ),
        command("success"),
    ]
    episode = run_events(events) / "0"

    observations = pq.read_table(episode / "obs/arms/right/state.parquet")
    assert observations.schema.names == [
        "timestamp",
        "qpos",
        "tmos",
        "motor_status",
        "bus",
        "meta_timestamp",
        "meta_start_epoch",
    ]
    assert observations.schema.field("tmos").type == pa.list_(pa.int32())
    assert observations.drop_columns("timestamp").to_pylist() == [
        {
            "qpos": [0.25, 0.5],
            "tmos": [31, 32],
            "motor_status": ["ENABLED", "ENABLED"],
            "bus": {"carrier": True, "bus_off": 0},
            "meta_timestamp": 10,
            "meta_start_epoch": 3,
        }
    ]
    # An entry that only some messages have is null in the rows of the others.
    actions = pq.read_table(episode / "action/arms/right/state.parquet")
    assert actions.drop_columns(["timestamp", "qpos"]).to_pylist() == [
        {
            "meta_timestamp": 11,
            "meta_chunk_id": "a",
            "meta_blended_chunk_id": None,
            "meta_row_timestamps_ns": None,
        },
        {
            "meta_timestamp": 12,
            "meta_chunk_id": "b",
            "meta_blended_chunk_id": "a",
            "meta_row_timestamps_ns": [12, 13],
        },
    ]


def test_a_table_input_holds_its_metadata_too(run_events):
    events = [
        command("start"),
        message("table_receipts", pa.array([{"status": "adopted"}]), timestamp=10),
        command("success"),
    ]
    episode = run_events(events) / "0"

    table = pq.read_table(episode / "tables/receipts.parquet")
    assert table.to_pylist() == [{"status": "adopted", "meta_timestamp": 10}]


def test_a_field_named_like_a_metadata_column_is_refused(tmp_path):
    spool = TableSpool(tmp_path, "arm_right_action")
    with pytest.raises(ValueError, match="gives the column meta_chunk_id twice"):
        spool.append(pa.array([{"meta_chunk_id": "a"}]), {"chunk_id": "b"})


def test_a_metadata_entry_of_another_type_is_refused(tmp_path):
    spool = TableSpool(tmp_path, "arm_right_action")
    spool.append(pa.array([{"qpos": [0.5]}]), {"step": 1})
    spool.append(pa.array([{"qpos": [0.5]}]), {"step": "two"})
    with pytest.raises(ValueError, match="type changed.*arm_right_action"):
        spool.flush()


def test_a_wrapped_new_position_is_the_arm_position(run_events):
    events = [
        command("start"),
        message(
            "arm_right_action",
            pa.array([{"new_position": {"qpos": [0.5]}}]),
            timestamp=9,
        ),
        command("success"),
    ]
    episode = run_events(events) / "0"

    table = pq.read_table(episode / "action/arms/right/state.parquet")
    assert table["qpos"].to_pylist() == [[0.5]]


def make_writer(tmp_path):
    dataset = DatasetWriter(tmp_path / "dataset", {})
    episode = Episode(number=0)
    return dataset, episode, dataset.create_episode_writer(episode)


def write(writer, input_id, value, timestamp, metadata=None):
    path, bare = state_output(input_id)
    writer.write_row(
        path, input_id, value, metadata or {}, timestamp=timestamp, bare=bare
    )


def test_pending_row_does_not_retain_input_buffer(tmp_path):
    dataset, episode, writer = make_writer(tmp_path)
    backing = np.arange(100_000, dtype=np.float32)
    owner = weakref.ref(backing)
    # A tiny Arrow slice can keep a much larger underlying allocation alive.
    value = pa.array(backing).slice(0, 8)
    write(writer, "arm_right_observation", value, 123)
    del value, backing
    gc.collect()
    assert owner() is None
    dataset.finish_episode(episode, writer=writer)
    table = pq.read_table(tmp_path / "dataset/episodes/0/obs/arms/right/state.parquet")
    assert table["qpos"].to_pylist() == [list(range(8))]


def test_multibatch_episode_preserves_values_and_order(tmp_path, monkeypatch):
    monkeypatch.setattr(TableSpool, "BATCH_ROWS", 7)
    dataset, episode, writer = make_writer(tmp_path)
    timestamps = [1_700_000_000_123_456_789 + i for i in range(100)]
    for i, timestamp in enumerate(timestamps):
        value = pa.array([{"qpos": [float(i)], "qvel": [0.5]}])
        for side in ("left", "right"):
            for kind in ("action", "observation"):
                write(
                    writer, f"arm_{side}_{kind}", value, timestamp, {"chunk_id": str(i)}
                )
        write(writer, "lifter_elevation_action", pa.array([float(i)]), timestamp)
        assert all(len(spool.rows) < 7 for spool in writer._spools.values())
    dataset.finish_episode(episode, writer=writer)
    base = tmp_path / "dataset/episodes/0"
    assert not (base / ".state-spool").exists()
    for side in ("left", "right"):
        for kind in ("action", "obs"):
            table = pq.read_table(base / kind / "arms" / side / "state.parquet")
            assert table["timestamp"].cast(pa.int64()).to_pylist() == timestamps
            assert table["qpos"].to_pylist() == [[float(i)] for i in range(100)]
            assert table["qvel"].to_pylist() == [[0.5]] * 100
            assert table["meta_chunk_id"].to_pylist() == [str(i) for i in range(100)]
    table = pq.read_table(base / "action/lifter/elevation.parquet")
    assert table["value"].to_pylist() == [[float(i)] for i in range(100)]


def test_commit_failure_can_retry_after_more_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(TableSpool, "BATCH_ROWS", 2)
    dataset, episode, writer = make_writer(tmp_path)
    for i in range(3):
        write(writer, "arm_left_action", pa.array([float(i)]), i)
    original = dataset._write_metadata_file

    def fail():
        raise OSError("metadata disk failure")

    monkeypatch.setattr(dataset, "_write_metadata_file", fail)
    with pytest.raises(OSError, match="metadata disk failure"):
        dataset.finish_episode(episode, writer=writer)
    assert not (tmp_path / "dataset/episodes/0").exists()
    write(writer, "arm_left_action", pa.array([3.0]), 3)
    monkeypatch.setattr(dataset, "_write_metadata_file", original)
    dataset.finish_episode(episode, writer=writer)
    table = pq.read_table(
        tmp_path / "dataset/episodes/0/action/arms/left/state.parquet"
    )
    assert table["qpos"].to_pylist() == [[float(i)] for i in range(4)]


def test_cancel_removes_flushed_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(TableSpool, "BATCH_ROWS", 1)
    _, _, writer = make_writer(tmp_path)
    write(writer, "lifter_elevation_observation", pa.array([1.0]), 1)
    assert list((tmp_path / "dataset/episodes/.partial-0").rglob("*.parquet"))
    writer.cancel()
    assert not list((tmp_path / "dataset/episodes").iterdir())
