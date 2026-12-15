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

"""Tests for the source-time rule shared by the observer and the recorder."""

# ruff: noqa: D103

import datetime
import hashlib
import math
import pathlib

import pytest

from dora_openarm_dataset_recorder import source_time
from dora_openarm_dataset_recorder.source_time import SourceTime, to_ns

# source_time.py is byte-identical in dora-openarm-observer and
# dora-openarm-dataset-recorder. This digest is the same in both repositories:
# a change to one copy must be made to the other copy and to both tests.
SHARED_SHA256 = "4b4078d0287126113c0b8ebcb9b7f35f27b4817fcc60106113eb1b6f5cc4cd17"

MESSAGE_NS = 1_700_000_000_123_456_789
SNAPSHOT_NS = MESSAGE_NS - 5_000_000
MESSAGE_DATETIME = datetime.datetime(
    2026, 1, 1, 0, 0, 0, 123457, tzinfo=datetime.timezone.utc
)
MESSAGE_DATETIME_NS = math.ceil(MESSAGE_DATETIME.timestamp() * 1_000_000_000)


def test_module_is_the_shared_copy():
    content = pathlib.Path(source_time.__file__).read_bytes()
    assert hashlib.sha256(content).hexdigest() == SHARED_SHA256


def test_to_ns_keeps_integers_and_rounds_datetimes_up():
    assert to_ns(MESSAGE_NS) == MESSAGE_NS
    assert to_ns(0) == 0
    assert to_ns(MESSAGE_DATETIME) == MESSAGE_DATETIME_NS
    assert type(to_ns(MESSAGE_DATETIME)) is int
    assert abs(MESSAGE_DATETIME_NS - 1_767_225_600_123_457_000) < 1_000


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [(MESSAGE_NS, MESSAGE_NS), (MESSAGE_DATETIME, MESSAGE_DATETIME_NS)],
)
def test_camera_uses_the_message_timestamp(timestamp, expected):
    metadata = {
        "timestamp": timestamp,
        "observation_timestamp": SNAPSHOT_NS,
        "encoding": "jpeg",
    }
    assert SourceTime().camera(metadata) == expected


def test_camera_requires_the_message_timestamp():
    with pytest.raises(KeyError):
        SourceTime().camera({"observation_timestamp": SNAPSHOT_NS})


@pytest.mark.parametrize(
    ("metadata", "field", "expected"),
    [
        (
            {"timestamp": MESSAGE_DATETIME, "observation_timestamp": SNAPSHOT_NS},
            "observation_timestamp",
            SNAPSHOT_NS,
        ),
        (
            {"timestamp": MESSAGE_NS, "observation_timestamp": 0},
            "observation_timestamp",
            0,
        ),
        (
            {"timestamp": MESSAGE_NS, "observation_timestamp": MESSAGE_DATETIME},
            "observation_timestamp",
            MESSAGE_DATETIME_NS,
        ),
        ({"timestamp": MESSAGE_NS}, "timestamp", MESSAGE_NS),
        ({"timestamp": MESSAGE_DATETIME}, "timestamp", MESSAGE_DATETIME_NS),
    ],
)
def test_first_joint_state_selects_the_field(capsys, metadata, field, expected):
    rule = SourceTime()
    assert rule.joint_state("arm_right", metadata) == expected
    assert rule.joint_state_field == field
    assert capsys.readouterr().out == f"Arm observation timestamp field: {field}\n"


def test_selected_field_applies_to_both_arms_for_the_process_lifetime(capsys):
    rule = SourceTime()
    rule.joint_state("arm_left", {"timestamp": MESSAGE_NS})
    # A later snapshot time is ignored once "timestamp" is selected.
    metadata = {"timestamp": MESSAGE_NS + 1, "observation_timestamp": SNAPSHOT_NS}
    assert rule.joint_state("arm_right", metadata) == MESSAGE_NS + 1
    assert rule.joint_state("arm_left", metadata) == MESSAGE_NS + 1
    assert capsys.readouterr().out.count("Arm observation timestamp field") == 1


def test_missing_selected_field_is_an_error():
    rule = SourceTime()
    rule.joint_state(
        "arm_left", {"timestamp": MESSAGE_NS, "observation_timestamp": SNAPSHOT_NS}
    )
    with pytest.raises(
        ValueError, match="arm_right.*locked timestamp field 'observation_timestamp'"
    ):
        rule.joint_state("arm_right", {"timestamp": MESSAGE_NS})


def test_joint_state_selection_does_not_affect_cameras():
    rule = SourceTime()
    metadata = {"timestamp": MESSAGE_NS, "observation_timestamp": SNAPSHOT_NS}
    assert rule.joint_state("arm_right", metadata) == SNAPSHOT_NS
    assert rule.camera(metadata) == MESSAGE_NS
