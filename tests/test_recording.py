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

"""Settings, inputs, tables, commands and memory: one test for each rule of the README."""

import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

import dora_openarm_dataset_recorder.main as recorder
from dora_openarm_dataset_recorder.main import (
    DatasetWriter,
    Episode,
    state_output,
)
from dora_openarm_dataset_recorder.table_spool import TableSpool


class FakeNode:
    def __init__(self, events, inputs=()):
        self.events = iter(events)
        self.inputs = {name: "source/output" for name in inputs}
        self.results = []

    def send_output(self, name, value, metadata=None):
        assert name == "result"
        self.results.append(json.loads(value[0].as_py()))

    def next(self, timeout=None):
        return next(self.events, None)

    def dataflow_descriptor(self):
        return {"nodes": []}

    def node_config(self):
        return {"inputs": self.inputs, "outputs": ["result"]}


@pytest.fixture(autouse=True)
def _no_outside_settings(monkeypatch):
    for name in os.environ:
        if name.startswith("RECORDER_") or name in (
            "OPENARM_CONFIG",
            "DORA_NODE_CONFIG",
        ):
            monkeypatch.delenv(name)


@pytest.fixture
def run_events(monkeypatch, tmp_path):
    def run(events, inputs=()):
        monkeypatch.setenv("RECORDER_DATASET_DIR", str(tmp_path / "dataset"))
        monkeypatch.setattr(recorder.dora, "Node", lambda: FakeNode(events, inputs))
        recorder.main([])
        return tmp_path / "dataset" / "episodes"

    return run


def command(name, **metadata):
    return message("command", pa.array([name]), **metadata)


def message(input_id, value, **metadata):
    if not isinstance(value, pa.Array):
        value = pa.array([value])
    return {"type": "INPUT", "id": input_id, "value": value, "metadata": metadata}


# ── Settings ─────────────────────────────────────────────────────────────────


def experiment_file(monkeypatch, tmp_path, nodes):
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump({"nodes": nodes}))
    monkeypatch.setenv("OPENARM_CONFIG", str(path))
    monkeypatch.setenv("DORA_NODE_CONFIG", "node_id: recorder\n")


def test_arguments_then_variables_then_the_experiment_file(monkeypatch, tmp_path):
    seen = []

    def collect(metadata, settings, node):
        seen.append(settings)
        raise StopIteration

    monkeypatch.setattr(recorder.dora, "Node", lambda: None)
    monkeypatch.setattr(recorder, "_collect_dynamic_metadata", collect)
    experiment_file(
        monkeypatch,
        tmp_path,
        {
            "recorder": {"dataset_dir": "/file", "docker_image": "registry/model:1"},
            "evaluation-ui": {"dataset_dir": "/ui"},
        },
    )
    monkeypatch.setenv("RECORDER_OPERATION_TYPE", "teleop")
    monkeypatch.setenv("RECORDER_DATASET_DIR", "/env")
    with pytest.raises(StopIteration):
        recorder.main(["--operation-type", "rollout"])

    assert seen[0].model_dump() == {
        "dataset_dir": "/env",
        "metadata_file": None,
        "operation_type": "rollout",
        "docker_image": "registry/model:1",
    }


def test_a_setting_the_recorder_does_not_have_stops_it_before_it_starts(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(recorder.dora, "Node", lambda: pytest.fail("Node started"))
    experiment_file(
        monkeypatch, tmp_path, {"recorder": {"dataset_dir": "/data", "name": "x"}}
    )
    with pytest.raises(SystemExit, match="name: unknown setting"):
        recorder.main([])


# ── Inputs ───────────────────────────────────────────────────────────────────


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


def test_the_metadata_lists_every_action_and_observation_input(run_events):
    """Under frequencies, without a rate where the dataflow does not give one."""
    inputs = [
        "command",
        "arm_right_action",
        "vr_right_action",
        "lifter_elevation_observation",
        "table_receipts",
    ]
    episodes = run_events([command("start"), command("success")], inputs=inputs)
    metadata = yaml.safe_load((episodes.parent / "metadata.yaml").read_text())
    assert metadata["frequencies"]["action"] == {
        "arms": {"right": None},
        "vr": {"right": None},
    }
    assert metadata["frequencies"]["obs"] == {
        "arms": {},
        "lifter": {"elevation": None},
    }


# ── Tables ───────────────────────────────────────────────────────────────────


def test_a_table_holds_the_fields_and_the_metadata_of_its_messages(run_events):
    """Every field with its type, every metadata entry; a column a row lacks is null."""
    state_type = pa.struct(
        [
            ("qpos", pa.list_(pa.float32())),
            ("tmos", pa.list_(pa.int32())),
            ("motor_status", pa.list_(pa.string())),
            ("bus", pa.struct([("carrier", pa.bool_()), ("bus_off", pa.int64())])),
        ]
    )
    state = {
        "qpos": [0.25, 0.5],
        "tmos": [31, 32],
        "motor_status": ["ENABLED", "ENABLED"],
        "bus": {"carrier": True, "bus_off": 0},
    }
    events = [
        command("start"),
        message(
            "arm_right_observation",
            pa.array([state], type=state_type),
            timestamp=10,
            start_epoch=3,
        ),
        message("arm_right_action", {"qpos": [0.5]}, timestamp=11, chunk_id="a"),
        message(
            "arm_right_action",
            {"qpos": [0.5]},
            timestamp=12,
            chunk_id="b",
            blended_chunk_id="a",
            row_timestamps_ns=[12, 13],
        ),
        # A message that is a bare array is one column. Whatever the sender's
        # precision, an action or observation is stored as float32.
        message(
            "lifter_elevation_observation", pa.array([0.75]), timestamp=13, gain=0.5
        ),
        # A table input has no timestamp column of its own.
        message("table_receipts", {"status": "adopted"}, timestamp=14),
        message("table_receipts", {"status": "rejected", "reason": "late"}),
        command("success"),
    ]
    episode = run_events(events) / "0"

    observations = pq.read_table(episode / "obs/arms/right/state.parquet")
    assert observations.schema == pa.schema(
        [
            ("timestamp", pa.timestamp("ns")),
            *state_type,
            (
                "metadata",
                pa.struct([("timestamp", pa.int64()), ("start_epoch", pa.int64())]),
            ),
        ]
    )
    assert observations.drop_columns("timestamp").to_pylist() == [
        {**state, "metadata": {"timestamp": 10, "start_epoch": 3}}
    ]
    actions = pq.read_table(episode / "action/arms/right/state.parquet")
    assert actions["metadata"].to_pylist() == [
        {
            "timestamp": 11,
            "chunk_id": "a",
            "blended_chunk_id": None,
            "row_timestamps_ns": None,
        },
        {
            "timestamp": 12,
            "chunk_id": "b",
            "blended_chunk_id": "a",
            "row_timestamps_ns": [12, 13],
        },
    ]
    elevation = pq.read_table(episode / "obs/lifter/elevation.parquet")
    assert elevation.schema.field("value").type == pa.list_(pa.float32())
    assert elevation.schema.field("metadata").type.field("gain").type == pa.float64()
    assert elevation.drop_columns("timestamp").to_pylist() == [
        {"value": [0.75], "metadata": {"timestamp": 13, "gain": 0.5}}
    ]
    receipts = pq.read_table(episode / "tables/receipts.parquet")
    assert receipts.to_pylist() == [
        {"status": "adopted", "reason": None, "metadata": {"timestamp": 14}},
        {"status": "rejected", "reason": "late", "metadata": {"timestamp": None}},
    ]


def test_an_action_or_observation_holds_the_state_fields_and_no_other(run_events):
    """A field with another name is left out."""
    sample = {"pose": [0.5] * 8, "controller": "right", "qpos": [0.25]}
    events = [
        command("start"),
        message("vr_right_action", sample, timestamp=10),
        command("success"),
    ]
    episode = run_events(events) / "0"

    action = pq.read_table(episode / "action/vr/right.parquet")
    assert action.drop_columns(["timestamp", "metadata"]).to_pylist() == [
        {"pose": sample["pose"], "qpos": sample["qpos"]}
    ]


def test_only_messages_of_the_open_episode_are_recorded(run_events):
    events = [
        message("table_receipts", {"id": "before"}, episode_attempt_id="attempt-1"),
        command("start", episode_attempt_id="attempt-1"),
        message("table_receipts", {"id": "previous"}, episode_attempt_id="attempt-0"),
        message("table_receipts", {"id": "current"}, episode_attempt_id="attempt-1"),
        message("table_receipts", {"id": "unnamed"}),
        command("success"),
        message("table_receipts", {"id": "after"}, episode_attempt_id="attempt-1"),
    ]
    episode = run_events(events) / "0"

    table = pq.read_table(episode / "tables/receipts.parquet")
    assert table["id"].to_pylist() == ["current", "unnamed"]


def test_a_message_observed_before_the_episode_started_is_not_recorded(run_events):
    """Whenever it arrives; the command an arm holds at the start is recorded."""
    frame = pa.array([1], type=pa.uint8())
    events = [
        command("start", timestamp=100),
        # Read by the arm, taken by the camera or sent before the start.
        message("arm_right_observation", {"qpos": [0.1]}, observation_timestamp=99),
        message("camera_head", frame, observation_timestamp=99, encoding="jpg"),
        message("arm_right_action", {"qpos": [0.2]}, timestamp=99),
        # At the start or after it.
        message("arm_right_observation", {"qpos": [0.3]}, observation_timestamp=100),
        message("camera_head", frame, observation_timestamp=100, encoding="jpg"),
        # Reported after the start, the command the arm has held since before it.
        message(
            "arm_right_action", {"qpos": [0.4]}, timestamp=101, dispatch_timestamp=90
        ),
        command("success"),
    ]
    episodes = run_events(events)

    observation = pq.read_table(episodes / "0/obs/arms/right/state.parquet")
    assert observation["qpos"].to_pylist() == [[pytest.approx(0.3)]]
    assert [path.name for path in (episodes / "0/cameras/head").iterdir()] == [
        "100.jpg"
    ]
    action = pq.read_table(episodes / "0/action/arms/right/state.parquet")
    assert action["qpos"].to_pylist() == [[pytest.approx(0.4)]]
    assert action["timestamp"].cast(pa.int64()).to_pylist() == [90]
    metadata = yaml.safe_load((episodes.parent / "metadata.yaml").read_text())
    assert metadata["episodes"][0]["start_timestamp"] == 100


# ── Commands ─────────────────────────────────────────────────────────────────


def read_metadata(tmp_path):
    return yaml.safe_load((tmp_path / "dataset/metadata.yaml").read_text("utf-8"))


def test_the_settings_and_the_commands_make_metadata_yaml(monkeypatch, tmp_path):
    """dataset_dir is the dataset itself; a payload cannot say which episode or how it ended."""
    source = tmp_path / "source.yaml"
    source.write_text("tasks:\n- prompt: pick\n", encoding="utf-8")
    events = [
        command(
            "metadata",
            payload=json.dumps(
                {"dataset": {"evaluation": {"checkpoint": {"path": "/models/run"}}}}
            ),
        ),
        command(
            "start",
            episode_attempt_id="attempt-1",
            payload=json.dumps(
                {
                    "episode_number": 4,
                    "task_index": 0,
                    "episode": {"source": "rollout", "experiment_config": {"seed": 1}},
                }
            ),
        ),
        command(
            "success",
            payload=json.dumps(
                {
                    "episode": {
                        "note": "clean grasp",
                        "experiment_config": {"temperature": 0.2},
                        "id": "wrong",
                        "success": False,
                    }
                }
            ),
        ),
    ]
    monkeypatch.setattr(recorder.dora, "Node", lambda: FakeNode(events))
    recorder.main(
        [
            f"--dataset-dir={tmp_path / 'dataset'}",
            f"--metadata-file={source}",
            "--operation-type=rollout",
            "--docker-image=registry/model:1",
        ]
    )

    assert sorted(path.name for path in (tmp_path / "dataset").iterdir()) == [
        "episodes",
        "metadata.yaml",
    ]
    metadata = read_metadata(tmp_path)
    assert metadata["version"] == "0.7.0"
    assert metadata["tasks"] == [{"prompt": "pick"}]
    assert metadata["operation_type"] == "rollout"
    assert metadata["model"] == {"docker_image": "registry/model:1"}
    assert metadata["evaluation"] == {"checkpoint": {"path": "/models/run"}}
    assert metadata["episodes"] == [
        {
            "source": "rollout",
            "experiment_config": {"seed": 1, "temperature": 0.2},
            "note": "clean grasp",
            "id": "4",
            "success": True,
            "task_index": 0,
            "episode_attempt_id": "attempt-1",
        }
    ]


@pytest.mark.parametrize(
    ("bad", "found"),
    [
        # Refused when it arrives: a table input takes one struct, and no field
        # of it can have the name of the metadata column.
        ([message("table_receipts", pa.array([1.0, 2.0]))], "record"),
        ([message("table_receipts", {"metadata": 1}, step=1)], "record"),
        # A column keeps the type its first message gave it.
        (
            [
                message("table_receipts", {"id": "x"}),
                message("table_receipts", {"id": 1}),
            ],
            "record",
        ),
        # A metadata entry of another type is found when the rows are staged,
        # here by the command that ends the episode.
        (
            [
                message("table_receipts", {"id": "x"}, step=1),
                message("table_receipts", {"id": "y"}, step="two"),
            ],
            "success",
        ),
    ],
)
def test_a_bad_message_ends_its_episode_and_not_the_recorder(
    monkeypatch, tmp_path, bad, found
):
    events = [
        command("start", episode_number=1),
        *bad,
        message("table_receipts", {"id": "late"}),
        command("success"),
        command("success"),
        command("cancel"),
        command("start", episode_number=2),
        message("table_receipts", {"id": "good"}),
        command("success"),
    ]
    node = FakeNode(events)
    monkeypatch.setenv("RECORDER_DATASET_DIR", str(tmp_path / "dataset"))
    monkeypatch.setattr(recorder.dora, "Node", lambda: node)
    recorder.main([])

    # The sender of the commands is told once why, and each time it tries to save.
    failed = [result for result in node.results if not result["ok"]]
    assert [result["command"] for result in failed] == (
        ["record", "success", "success"]
        if found == "record"
        else ["success", "success"]
    )
    assert all(result["episode_id"] == "1" for result in failed)
    assert all("table_receipts" in result["error"] for result in failed)
    assert all("cancel it" in result["error"] for result in failed[-2:])
    # The next episode is recorded as usual.
    dataset = tmp_path / "dataset"
    metadata = yaml.safe_load((dataset / "metadata.yaml").read_text("utf-8"))
    assert [episode["id"] for episode in metadata["episodes"]] == ["2"]
    assert [path.name for path in (dataset / "episodes").iterdir()] == ["2"]
    assert len(list((dataset / "orphaned").glob(".partial-1.*"))) == 1
    table = pq.read_table(dataset / "episodes/2/tables/receipts.parquet")
    assert table["id"].to_pylist() == ["good"]


def test_quit_sets_an_episode_that_cannot_be_saved_aside(monkeypatch, tmp_path):
    events = [
        command("start", episode_number=1),
        message("table_receipts", pa.array([1.0, 2.0])),
        command("quit"),
        command("start", episode_number=2),
    ]
    node = FakeNode(events)
    monkeypatch.setenv("RECORDER_DATASET_DIR", str(tmp_path / "dataset"))
    monkeypatch.setattr(recorder.dora, "Node", lambda: node)
    recorder.main([])

    assert [(result["command"], result["ok"]) for result in node.results] == [
        ("start", True),
        ("record", False),
        ("quit", False),
    ]
    dataset = tmp_path / "dataset"
    assert not list((dataset / "episodes").iterdir())
    assert len(list((dataset / "orphaned").glob(".partial-1.*"))) == 1


def make_writer(tmp_path):
    dataset = DatasetWriter(tmp_path / "dataset", {})
    episode = Episode(number=0)
    return dataset, episode, dataset.create_episode_writer(episode)


def write(writer, input_id, value, timestamp, metadata=None):
    path, bare = state_output(input_id)
    writer.write_row(
        path, input_id, value, metadata or {}, timestamp=timestamp, bare=bare
    )


def test_a_cancelled_episode_is_set_aside_with_its_rows(tmp_path, monkeypatch):
    """Also the rows that were still in memory; nothing of it stays among the episodes."""
    monkeypatch.setattr(TableSpool, "BATCH_ROWS", 2)
    dataset, _, writer = make_writer(tmp_path)
    for i in range(3):
        write(writer, "lifter_elevation_observation", pa.array([float(i)]), i)
    writer.cancel()

    assert not list((tmp_path / "dataset/episodes").iterdir())
    assert dataset._episode_results == []
    (kept,) = (tmp_path / "dataset/orphaned").iterdir()
    assert kept.name.startswith(".partial-0.")
    assert [path.name for path in kept.iterdir()] == ["obs"]
    table = pq.read_table(kept / "obs/lifter/elevation.parquet")
    assert table["value"].to_pylist() == [[0.0], [1.0], [2.0]]


def test_a_failed_commit_leaves_the_episode_open_for_a_retry(tmp_path, monkeypatch):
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
    episodes = tmp_path / "dataset/episodes"
    assert [path.name for path in episodes.iterdir()] == [".partial-0"]
    assert dataset._episode_results == []

    write(writer, "arm_left_action", pa.array([3.0]), 3)
    monkeypatch.setattr(dataset, "_write_metadata_file", original)
    dataset.finish_episode(episode, writer=writer)
    table = pq.read_table(episodes / "0/action/arms/left/state.parquet")
    assert table["qpos"].to_pylist() == [[float(i)] for i in range(4)]


def test_a_restart_keeps_the_dataset_and_sets_aside_what_a_stopped_run_left(tmp_path):
    """Left behind: an episode that was not finished, and one that is not in the metadata."""
    initial = {"tasks": [{"name": "pick"}]}
    dataset = DatasetWriter(tmp_path / "dataset", initial)
    dataset.update_metadata(
        {"dataset": {"evaluation": {"checkpoint": {"path": "first"}}}}
    )
    dataset.finish_episode(Episode(number=2, metadata={"source": "rollout"}))
    episodes = tmp_path / "dataset/episodes"
    for name in ("2", ".partial-9", "8"):
        (episodes / name).mkdir(parents=True)
        (episodes / name / "frame.jpeg").write_bytes(b"frame")

    resumed = DatasetWriter(tmp_path / "dataset", initial)
    resumed.update_metadata(
        {"dataset": {"evaluation": {"checkpoint": {"description": "candidate A"}}}}
    )

    metadata = read_metadata(tmp_path)
    assert metadata["evaluation"]["checkpoint"] == {
        "path": "first",
        "description": "candidate A",
    }
    assert [episode["id"] for episode in metadata["episodes"]] == ["2"]
    assert [path.name for path in episodes.iterdir()] == ["2"]
    for pattern in (".partial-9.*", "8.*"):
        (kept,) = (tmp_path / "dataset/orphaned").glob(pattern)
        assert (kept / "frame.jpeg").read_bytes() == b"frame"


# ── Recording memory ─────────────────────────────────────────────────────────


def test_a_long_episode_is_staged_in_batches_and_assembled_in_order(
    tmp_path, monkeypatch
):
    """Memory holds less than one batch; a column first seen in a late batch fits."""
    monkeypatch.setattr(TableSpool, "BATCH_ROWS", 7)
    dataset, episode, writer = make_writer(tmp_path)
    for i in range(100):
        metadata = {"chunk_id": str(i)} if i >= 50 else {}
        write(writer, "arm_left_action", pa.array([{"qpos": [float(i)]}]), i, metadata)
        assert all(len(spool.rows) < 7 for spool in writer._spools.values())
    dataset.finish_episode(episode, writer=writer)

    base = tmp_path / "dataset/episodes/0"
    assert not (base / ".state-spool").exists()
    table = pq.read_table(base / "action/arms/left/state.parquet")
    assert table["timestamp"].cast(pa.int64()).to_pylist() == list(range(100))
    assert table["qpos"].to_pylist() == [[float(i)] for i in range(100)]
    assert table["metadata"].to_pylist() == [{"chunk_id": None}] * 50 + [
        {"chunk_id": str(i)} for i in range(50, 100)
    ]
