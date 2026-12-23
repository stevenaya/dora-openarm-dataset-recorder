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

import os

import pyarrow as pa
import pytest
import yaml

import dora_openarm_dataset_recorder.main as recorder


@pytest.fixture(autouse=True)
def _no_outside_settings(monkeypatch):
    for name in os.environ:
        if name.startswith("RECORDER_") or name in (
            "OPENARM_CONFIG",
            "DORA_NODE_CONFIG",
        ):
            monkeypatch.delenv(name)


def start(monkeypatch, tmp_path, args=(), env=None, experiment=None):
    """Start the recorder; return the settings it would run with."""
    seen = []

    def collect(metadata, settings, node):
        seen.append(settings)
        raise StopIteration

    monkeypatch.setattr(recorder.dora, "Node", lambda: None)
    monkeypatch.setattr(recorder, "_collect_dynamic_metadata", collect)
    monkeypatch.setenv("DORA_NODE_CONFIG", "node_id: recorder\n")
    if experiment is not None:
        path = tmp_path / "experiment.yaml"
        path.write_text(yaml.safe_dump({"nodes": experiment}))
        monkeypatch.setenv("OPENARM_CONFIG", str(path))
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    with pytest.raises(StopIteration):
        recorder.main(list(args))
    return seen[0]


def test_arguments_then_variables_then_the_experiment_file(monkeypatch, tmp_path):
    settings = start(
        monkeypatch,
        tmp_path,
        args=["--operation-type", "rollout"],
        env={"RECORDER_OPERATION_TYPE": "teleop", "RECORDER_DATASET_DIR": "/env"},
        experiment={
            "recorder": {"dataset_dir": "/file", "docker_image": "registry/model:1"},
            "evaluation-ui": {"dataset_dir": "/ui"},
        },
    )
    assert settings.model_dump() == {
        "dataset_dir": "/env",
        "metadata_file": None,
        "operation_type": "rollout",
        "docker_image": "registry/model:1",
    }


@pytest.mark.parametrize(
    "experiment, message",
    [
        ({}, "dataset_dir: required"),
        ({"dataset_dir": ""}, "dataset_dir"),
        ({"dataset_dir": "/data", "name": "dataset"}, "name: unknown setting"),
        ({"dataset_dir": "/data", "operation_type": "replay"}, "operation_type"),
    ],
)
def test_bad_settings_stop_the_node_before_it_starts(
    monkeypatch, tmp_path, experiment, message
):
    monkeypatch.setattr(recorder.dora, "Node", lambda: pytest.fail("Node started"))
    monkeypatch.setenv("DORA_NODE_CONFIG", "node_id: recorder\n")
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump({"nodes": {"recorder": experiment}}))
    monkeypatch.setenv("OPENARM_CONFIG", str(path))
    with pytest.raises(SystemExit, match=message):
        recorder.main([])


class FakeNode:
    def __init__(self, events):
        self.events = iter(events)

    def next(self, timeout=None):
        return next(self.events, None)

    def dataflow_descriptor(self):
        return {"nodes": []}

    def node_config(self):
        return {"inputs": {}}


def test_dataset_dir_is_the_dataset_directory_itself(monkeypatch, tmp_path):
    """No name is appended: metadata.yaml lands directly in dataset_dir."""
    source = tmp_path / "source.yaml"
    source.write_text("tasks:\n- prompt: pick\n", encoding="utf-8")
    dataset_dir = tmp_path / "run" / "nested" / "my-dataset"
    events = [
        {
            "type": "INPUT",
            "id": "command",
            "value": pa.array([name]),
            "metadata": {},
        }
        for name in ("start", "success")
    ]
    monkeypatch.setattr(recorder.dora, "Node", lambda: FakeNode(events))
    recorder.main(
        [
            f"--dataset-dir={dataset_dir}",
            f"--metadata-file={source}",
            "--operation-type=rollout",
            "--docker-image=registry/model:1",
        ]
    )

    assert sorted(path.name for path in dataset_dir.iterdir()) == [
        "episodes",
        "metadata.yaml",
    ]
    metadata = yaml.safe_load((dataset_dir / "metadata.yaml").read_text("utf-8"))
    assert metadata["tasks"] == [{"prompt": "pick"}]
    assert metadata["operation_type"] == "rollout"
    assert metadata["model"] == {"docker_image": "registry/model:1"}
    assert [episode["id"] for episode in metadata["episodes"]] == ["0"]
