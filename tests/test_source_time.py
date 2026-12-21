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

"""The source-time rule the observer and the recorder share."""

# ruff: noqa: D103

import datetime
import math

import pytest

from dora_openarm_dataset_recorder.source_time import SourceTime

MESSAGE_NS = 1_700_000_000_123_456_789
SNAPSHOT_NS = MESSAGE_NS - 5_000_000
# dora-rs attaches the message send time to every event as a datetime.
MESSAGE_DATETIME = datetime.datetime(
    2026, 1, 1, 0, 0, 0, 123457, tzinfo=datetime.timezone.utc
)
MESSAGE_DATETIME_NS = math.ceil(MESSAGE_DATETIME.timestamp() * 1_000_000_000)


def test_a_frame_is_timed_by_its_message():
    rule = SourceTime()
    both = {"timestamp": MESSAGE_DATETIME, "observation_timestamp": SNAPSHOT_NS}
    # A datetime becomes integer nanoseconds, rounded up; a snapshot time is not a frame's.
    assert rule.camera(both) == MESSAGE_DATETIME_NS
    assert type(rule.camera(both)) is int
    assert rule.camera({"timestamp": MESSAGE_NS}) == MESSAGE_NS


@pytest.mark.parametrize(
    ("first", "field"),
    [
        (
            {"timestamp": MESSAGE_NS, "observation_timestamp": SNAPSHOT_NS},
            "observation_timestamp",
        ),
        ({"timestamp": MESSAGE_NS}, "timestamp"),
    ],
)
def test_the_first_arm_sample_picks_the_field_for_both_arms_for_good(
    capsys, first, field
):
    """The driver's snapshot time when it has one, else the message time."""
    rule = SourceTime()
    assert rule.joint_state("arm_left", first) == first[field]
    later = {"timestamp": MESSAGE_NS + 1, "observation_timestamp": SNAPSHOT_NS + 1}
    assert rule.joint_state("arm_right", later) == later[field]
    assert capsys.readouterr().out == f"Arm observation timestamp field: {field}\n"


def test_an_arm_sample_without_the_picked_field_is_an_error():
    rule = SourceTime()
    rule.joint_state(
        "arm_left", {"timestamp": MESSAGE_NS, "observation_timestamp": SNAPSHOT_NS}
    )
    with pytest.raises(
        ValueError, match="arm_right.*locked timestamp field 'observation_timestamp'"
    ):
        rule.joint_state("arm_right", {"timestamp": MESSAGE_NS})
