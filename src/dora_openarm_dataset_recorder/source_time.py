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
    """Select the source time of camera frames and joint-state samples."""

    def __init__(self):
        """Start with no joint-state field selected."""
        self.joint_state_field = None

    def camera(self, metadata):
        """Return the source time of a camera frame: its ``timestamp``."""
        return to_ns(metadata["timestamp"])

    def joint_state(self, input_id, metadata):
        """Return the source time of one arm joint-state sample.

        The first sample of either arm selects ``observation_timestamp`` if
        it is present, otherwise ``timestamp``, for both arms and for the
        lifetime of the process. Every later sample must carry that field.
        """
        if self.joint_state_field is None:
            self.joint_state_field = (
                "observation_timestamp"
                if "observation_timestamp" in metadata
                else "timestamp"
            )
            print(
                f"Arm observation timestamp field: {self.joint_state_field}",
                flush=True,
            )
        if self.joint_state_field not in metadata:
            raise ValueError(
                f"{input_id} is missing locked timestamp field "
                f"{self.joint_state_field!r}"
            )
        return to_ns(metadata[self.joint_state_field])
