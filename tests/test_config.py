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
import pytest
import yaml

from dora_openarm_dataset_recorder import config
import dora_openarm_dataset_recorder.main as recorder


def load(settings):
    return config.load({"RECORDER": json.dumps(settings)})


def test_defaults():
    assert load({"dataset_dir": "/data/run/dataset"}).model_dump() == {
        "dataset_dir": "/data/run/dataset",
        "metadata_file": None,
        "operation_type": "teleop",
        "docker_image": None,
    }


def test_all_keys():
    settings = load(
        {
            "dataset_dir": "/data/run/dataset",
            "metadata_file": "/data/metadata.yaml",
            "operation_type": "rollout",
            "docker_image": "registry/model:1",
        }
    )
    assert settings.metadata_file == "/data/metadata.yaml"
    assert settings.operation_type == "rollout"
    assert settings.docker_image == "registry/model:1"


def test_reads_the_process_environment(monkeypatch):
    monkeypatch.setenv("RECORDER", '{"dataset_dir": "somewhere"}')
    assert config.load().dataset_dir == "somewhere"


@pytest.mark.parametrize("environ", [{}, {"RECORDER": ""}, {"RECORDER": "{}"}])
def test_dataset_dir_is_required(environ):
    with pytest.raises(config.ConfigError) as error:
        config.load(environ)
    assert "RECORDER" in str(error.value)
    assert "dataset_dir: required key is missing" in str(error.value)


@pytest.mark.parametrize("key", ["directory", "name", "DATASET_DIR", "append"])
def test_unknown_key_names_the_variable_and_key(key):
    with pytest.raises(config.ConfigError) as error:
        load({"dataset_dir": "/data/run/dataset", key: "dataset"})
    assert "RECORDER" in str(error.value)
    assert f"{key}: unknown key" in str(error.value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dataset_dir", 3),
        ("dataset_dir", None),
        ("dataset_dir", ""),
        ("dataset_dir", ["/data", "dataset"]),
        ("metadata_file", 1),
        ("metadata_file", False),
        ("operation_type", "replay"),
        ("operation_type", None),
        ("docker_image", 1.5),
    ],
)
def test_bad_type(key, value):
    with pytest.raises(config.ConfigError, match=f"RECORDER[^\\n]*:\\n  {key}"):
        load({"dataset_dir": "/data/run/dataset", key: value})


@pytest.mark.parametrize("raw", ["{", "[]", '"/data/run/dataset"'])
def test_not_a_json_object(raw):
    with pytest.raises(config.ConfigError, match="RECORDER"):
        config.load({"RECORDER": raw})


class FakeNode:
    def __init__(self, events):
        self.events = events

    def __iter__(self):
        return iter(self.events)

    def dataflow_descriptor(self):
        return {"nodes": []}

    def node_config(self):
        return {"inputs": {}}


def test_invalid_settings_fail_before_node_start(monkeypatch):
    monkeypatch.setattr(recorder.dora, "Node", lambda: pytest.fail("Node started"))
    monkeypatch.delenv("RECORDER", raising=False)
    with pytest.raises(ValueError, match="RECORDER"):
        recorder.main()


def test_dataset_dir_is_the_dataset_directory_itself(monkeypatch, tmp_path):
    """No name is appended: metadata.yaml lands directly in dataset_dir."""
    source = tmp_path / "source.yaml"
    source.write_text("tasks:\n- prompt: pick\n", encoding="utf-8")
    dataset_dir = tmp_path / "run" / "nested" / "my-dataset"
    monkeypatch.setenv(
        "RECORDER",
        json.dumps(
            {
                "dataset_dir": str(dataset_dir),
                "metadata_file": str(source),
                "operation_type": "rollout",
                "docker_image": "registry/model:1",
            }
        ),
    )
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
    recorder.main()

    assert sorted(path.name for path in dataset_dir.iterdir()) == [
        "episodes",
        "metadata.yaml",
    ]
    metadata = yaml.safe_load((dataset_dir / "metadata.yaml").read_text("utf-8"))
    assert metadata["tasks"] == [{"prompt": "pick"}]
    assert metadata["operation_type"] == "rollout"
    assert metadata["model"] == {"docker_image": "registry/model:1"}
    assert [episode["id"] for episode in metadata["episodes"]] == ["0"]
