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

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import dora_openarm_dataset_recorder.main as recorder
from dora_openarm_dataset_recorder.table_spool import TableSpool


class FakeNode:
    def __init__(self, events):
        self.events = events

    def __iter__(self):
        return iter(self.events)

    def dataflow_descriptor(self):
        return {"nodes": []}

    def node_config(self):
        return {"inputs": {}}


@pytest.fixture
def run_events(monkeypatch, tmp_path):
    def run(events):
        monkeypatch.setenv(
            "RECORDER", json.dumps({"dataset_dir": str(tmp_path / "dataset")})
        )
        monkeypatch.setattr(recorder.dora, "Node", lambda: FakeNode(events))
        recorder.main()
        return tmp_path / "dataset" / "episodes"

    return run


def command(name, attempt=None):
    metadata = {"episode_number": 0}
    if attempt is not None:
        metadata["episode_attempt_id"] = attempt
    return {
        "type": "INPUT",
        "id": "command",
        "value": pa.array([name]),
        "metadata": metadata,
    }


def row(name, value, attempt=None):
    metadata = {} if attempt is None else {"episode_attempt_id": attempt}
    return {
        "type": "INPUT",
        "id": f"table_{name}",
        "value": value if isinstance(value, pa.Array) else pa.array([value]),
        "metadata": metadata,
    }


def test_columns_come_from_the_messages(run_events):
    """Later and missing fields are null; nothing is added, renamed or dropped."""
    actions = pa.array(
        [{"chunk_id": "a", "actions": [[0.5, 1.5], [2.5, 3.5]], "sent_ns": 7}],
        type=pa.struct(
            [
                ("chunk_id", pa.string()),
                ("actions", pa.list_(pa.list_(pa.float32()))),
                ("sent_ns", pa.int64()),
            ]
        ),
    )
    events = [
        command("start"),
        row("policy_requests", actions),
        row("policy_requests", {"chunk_id": "b", "reason": "late"}),
        row("executor_receipts", {"chunk_id": "a", "status": "adopted"}),
        command("success"),
    ]
    tables = run_events(events) / "0" / "tables"

    assert sorted(path.name for path in tables.iterdir()) == [
        "executor_receipts.parquet",
        "policy_requests.parquet",
    ]
    requests = pq.read_table(tables / "policy_requests.parquet")
    assert requests.schema == pa.schema(
        [
            ("chunk_id", pa.string()),
            ("actions", pa.list_(pa.list_(pa.float32()))),
            ("sent_ns", pa.int64()),
            ("reason", pa.string()),
        ]
    )
    assert requests.to_pylist() == [
        {
            "chunk_id": "a",
            "actions": [[0.5, 1.5], [2.5, 3.5]],
            "sent_ns": 7,
            "reason": None,
        },
        {"chunk_id": "b", "actions": None, "sent_ns": None, "reason": "late"},
    ]
    receipts = pq.read_table(tables / "executor_receipts.parquet")
    assert receipts.to_pylist() == [{"chunk_id": "a", "status": "adopted"}]


def test_only_rows_of_the_open_episode_are_recorded(run_events):
    events = [
        row("receipts", {"chunk_id": "before"}, "attempt-1"),
        command("start", "attempt-1"),
        row("receipts", {"chunk_id": "previous"}, "attempt-0"),
        row("receipts", {"chunk_id": "current"}, "attempt-1"),
        row("receipts", {"chunk_id": "unnamed"}),
        command("success"),
        row("receipts", {"chunk_id": "after"}, "attempt-1"),
    ]
    tables = run_events(events) / "0" / "tables"

    table = pq.read_table(tables / "receipts.parquet")
    assert table["chunk_id"].to_pylist() == ["current", "unnamed"]


def test_an_episode_without_an_attempt_id_takes_every_row(run_events):
    events = [
        command("start"),
        row("receipts", {"chunk_id": "a"}, "attempt-7"),
        command("success"),
    ]
    tables = run_events(events) / "0" / "tables"

    assert pq.read_table(tables / "receipts.parquet").num_rows == 1


def test_no_table_messages_no_tables_directory(run_events):
    events = [
        command("start"),
        {
            "type": "INPUT",
            "id": "arm_right_observation",
            "value": pa.array([0.25, 0.5], type=pa.float32()),
            "metadata": {"timestamp": 1_700_000_000_000_000_000},
        },
        command("success"),
    ]
    episode = run_events(events) / "0"

    assert (episode / "obs").is_dir()
    assert not (episode / "tables").exists()


def test_a_cancelled_episode_leaves_no_table(run_events):
    events = [
        command("start"),
        row("receipts", {"chunk_id": "a"}),
        command("cancel"),
    ]
    episodes = run_events(events)

    assert list(episodes.iterdir()) == []


def test_a_column_type_change_stops_the_recorder(run_events):
    events = [
        command("start"),
        row("receipts", {"chunk_id": "a", "frozen": 3}),
        row("receipts", {"chunk_id": "b", "frozen": "three"}),
        command("success"),
    ]
    with pytest.raises(ValueError, match="receipts.frozen was int64, got string"):
        run_events(events)


@pytest.mark.parametrize(
    "value",
    [
        pa.array([1.0, 2.0], type=pa.float32()),
        pa.array([{"chunk_id": "a"}, {"chunk_id": "b"}]),
    ],
)
def test_a_message_must_be_one_struct(run_events, value):
    events = [command("start"), row("receipts", value), command("success")]
    with pytest.raises(ValueError, match="takes one struct per message"):
        run_events(events)


def test_columns_widen_across_staged_batches(tmp_path, monkeypatch):
    """A field first seen after earlier batches were staged still gets its type."""
    monkeypatch.setattr(TableSpool, "BATCH_ROWS", 2)
    spool = TableSpool(tmp_path / "spool", "requests")
    for index in range(5):
        message = {"chunk_id": str(index), "prior": None}
        if index == 4:
            message.update(prior=[[1.0]], frozen=2)
        spool.append(pa.array([message]))
    spool.write_to(tmp_path / "out" / "requests.parquet")

    table = pq.read_table(tmp_path / "out" / "requests.parquet")
    assert table["chunk_id"].to_pylist() == ["0", "1", "2", "3", "4"]
    assert table["prior"].to_pylist() == [None, None, None, None, [[1.0]]]
    assert table["frozen"].to_pylist() == [None, None, None, None, 2]
