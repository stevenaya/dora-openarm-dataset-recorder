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

"""Recorder settings, read from the ``RECORDER`` environment variable."""

import json
import os
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ENV_VAR = "RECORDER"


class ConfigError(ValueError):
    """The settings in the environment variable are not usable."""


class RecorderConfig(BaseModel):
    """Settings of the dataset recorder node."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    # The dataset directory itself: metadata.yaml and episodes/ live in it.
    dataset_dir: str = Field(min_length=1)
    # YAML file read as the initial dataset metadata.
    metadata_file: Optional[str] = None
    operation_type: Literal["teleop", "rollout"] = "teleop"
    # Docker image recorded as model.docker_image for rollouts.
    docker_image: Optional[str] = None


def _describe(error):
    lines = []
    for item in error.errors():
        key = ".".join(str(part) for part in item["loc"])
        if item["type"] == "extra_forbidden":
            lines.append(f"  {key}: unknown key")
        elif item["type"] == "missing":
            lines.append(f"  {key}: required key is missing")
        else:
            lines.append(f"  {key}: {item['msg']} (got {item['input']!r})")
    return "\n".join(lines)


def load(environ=None):
    """Read and validate the settings; unset or empty means no keys are set."""
    raw = (os.environ if environ is None else environ).get(ENV_VAR, "")
    if not raw.strip():
        data = {}
    else:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ConfigError(
                f"Environment variable {ENV_VAR} is not valid JSON: {error}"
            ) from None
        if not isinstance(data, dict):
            raise ConfigError(
                f"Environment variable {ENV_VAR} must hold a JSON object, "
                f"got {type(data).__name__}"
            )
    try:
        return RecorderConfig.model_validate(data)
    except ValidationError as error:
        raise ConfigError(
            f"Invalid settings in environment variable {ENV_VAR}:\n{_describe(error)}"
        ) from None
