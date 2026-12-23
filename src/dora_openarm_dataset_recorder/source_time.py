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

"""Source time of camera frames and joint-state samples.

This file is kept byte-identical in dora-openarm-observer and
dora-openarm-dataset-recorder; the two packages are separate and share no
code. The recorder stores the source time with every sample (the Parquet
``timestamp`` column and the camera image file name) and the observer reports
it in ``source_timestamps``. Both nodes must compute it here so that the two
values are equal for the same Dora message. Change both copies together.
"""

import datetime
import math


def to_ns(value):
    """Return a Dora metadata time as integer Unix nanoseconds.

    Integers are already nanoseconds. A ``datetime`` is the send time that
    dora-rs attaches to every message as ``timestamp``.
    """
    if isinstance(value, datetime.datetime):
        return math.ceil(value.timestamp() * 1_000_000_000)
    return value


class SourceTime:
    """Select the source time of camera frames and joint-state samples.

    A sample's source time is its ``observation_timestamp`` when the node that
    took it gives one (the arm node: when it read the state; the camera node:
    when the driver took the frame), otherwise the ``timestamp`` dora-rs
    attaches, the send time. The first sample decides which, for the lifetime
    of the process; a later sample without that field is an error.
    """

    def __init__(self):
        """Start with no field selected."""
        self.joint_state_field = None
        self.camera_fields = {}

    def camera(self, input_id, metadata):
        """Return the source time of one camera frame.

        Each camera selects its field with its first frame: cameras are
        separate nodes, and not all of them give ``observation_timestamp``.
        """
        if input_id not in self.camera_fields:
            self.camera_fields[input_id] = _field(metadata)
            print(
                f"{input_id} timestamp field: {self.camera_fields[input_id]}",
                flush=True,
            )
        return _read(input_id, self.camera_fields[input_id], metadata)

    def joint_state(self, input_id, metadata):
        """Return the source time of one arm joint-state sample.

        The first sample of either arm selects the field for both arms.
        """
        if self.joint_state_field is None:
            self.joint_state_field = _field(metadata)
            print(
                f"Arm observation timestamp field: {self.joint_state_field}",
                flush=True,
            )
        return _read(input_id, self.joint_state_field, metadata)


def _field(metadata):
    return (
        "observation_timestamp" if "observation_timestamp" in metadata else "timestamp"
    )


def _read(input_id, field, metadata):
    if field not in metadata:
        raise ValueError(f"{input_id} is missing locked timestamp field {field!r}")
    return to_ns(metadata[field])
