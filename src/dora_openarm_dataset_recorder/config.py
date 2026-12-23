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

"""Recorder settings: arguments ``--name``, variables ``RECORDER_NAME``, or the experiment file."""

from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from .settings import NodeSettings


class RecorderConfig(NodeSettings):
    """Settings of the dataset recorder node."""

    model_config = SettingsConfigDict(env_prefix="RECORDER_")

    # The dataset directory itself: metadata.yaml and episodes/ live in it.
    dataset_dir: str = Field(min_length=1)
    # YAML file read as the initial dataset metadata.
    metadata_file: Optional[str] = None
    operation_type: Literal["teleop", "rollout"] = "teleop"
    # Docker image recorded as model.docker_image for rollouts.
    docker_image: Optional[str] = None
