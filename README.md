# dora-openarm-dataset-recorder

A [Dora](https://dora-rs.ai/) node that records an OpenArm dataset: one
directory per episode, holding a table per action, observation and table input
and the frames of each camera, and one `metadata.yaml` that lists the episodes
and describes the dataset. The inputs are stored as they come; nothing is
resampled, aligned or re-encoded.

## Usage

```yaml
- id: recorder
  path: dora-openarm-dataset-recorder
  args: --dataset-dir /data/run/dataset --operation-type rollout
  inputs:
    command:
      source: evaluation-ui/recorder_command
      queue_size: 10
    arm_right_action:
      source: arm-right/commanded_position
      queue_size: 250
    arm_right_observation:
      source: arm-right/state
      queue_size: 250
    arm_left_action:
      source: arm-left/commanded_position
      queue_size: 250
    arm_left_observation:
      source: arm-left/state
      queue_size: 250
    lifter_elevation_observation: lifter/elevation
    table_policy_requests: policy-server/record
    table_executor_receipts: actions-executor/receipt
    camera_wrist_right:
      source: camera-wrist-right/image_jpeg
      queue_size: 30
    camera_ceiling:
      source: camera-ceiling/image_jpeg
      queue_size: 30
  outputs:
    - result
```

Only `command` is needed; every other input is recorded when it is wired.

## What it does

- **Inputs.** The name of an input decides where it is written:

  | Input | Written to |
  | --- | --- |
  | `arm_<side>_action`, `arm_<side>_observation` | `action/arms/<side>/state.parquet`, `obs/arms/<side>/state.parquet` |
  | `<name>_<sub_name>_action`, `<name>_<sub_name>_observation` | `action/<name>/<sub_name>.parquet`, `obs/<name>/<sub_name>.parquet` |
  | `table_<name>` | `tables/<name>.parquet` |
  | `camera_<name>` | `cameras/<name>/<timestamp>.<encoding>` |
  | `ker_metadata` | `equipment.leader.ker` in `metadata.yaml` |

  `<name>` is the part before the first underscore: `lifter_elevation_action`
  is written to `action/lifter/elevation.parquet`. An input with any other name
  stops the node at startup with an error that names it.
- **Episodes.** `start` on `command` opens one, `success` and `fail` save it
  with that result, `cancel` sets it aside and `quit` ends the node. One
  episode is open at a time. A data message is recorded while an episode is
  open, when it was observed at or after the `start` was sent, and when it
  names no other episode attempt than the open one.
- **Tables.** A table has one row per message. Its columns are `timestamp`
  (actions and observations), the fields of the message with their Arrow
  types, and `metadata`, a struct with every entry of the message's Dora
  metadata. An action or observation keeps the fields `qpos`, `qvel`,
  `qtorque`, `tmos`, `trotor`, `motor_status`, `bus`, `pose` and `value`, as
  `float32`; a table input keeps every field as it is.
- **Times.** An arm observation and a camera frame are timed by
  `observation_timestamp` when their first message has one, else by Dora's
  send time; an action by `dispatch_timestamp` when it has one, else by the
  send time. The times are stored as they come: the recorder corrects no clock.
- **Cameras.** Each frame is written as one file when it arrives, with the
  bytes it came with and its time as the name.
- **Metadata.** The recorder is the only writer of `metadata.yaml`. It holds
  the settings and the initial metadata file, the rate of each input where the
  dataflow gives one, what `metadata` commands add, and one entry per saved
  episode with its id, result, task, attempt id, start time and the
  annotations the commands gave.
- **Results.** With the `result` output wired, every command is answered with
  whether it was carried out, and a data message that could not be recorded
  is reported once.
- **Failures.** A message that cannot be recorded ends its episode, not the
  recorder: the episode takes no more data, cannot be saved and is set aside
  by `cancel`. Nothing is deleted: a cancelled or interrupted episode is moved
  to `orphaned/`. An episode appears in `metadata.yaml` only once its
  directory is complete.

[docs/recording.md](docs/recording.md) describes the interfaces, the commands
and their payloads, episodes, times, tables, the dataset on disk and the edge
cases.

## Settings

Each setting is taken from the node's arguments (`--dataset-dir /data/run/dataset`),
else its environment variables (`RECORDER_DATASET_DIR=/data/run/dataset`), else
the experiment file that `OPENARM_CONFIG` names (under `nodes:` and the node's
id in the dataflow), else the default. `dora-openarm-dataset-recorder --help`
lists the arguments. An unknown key, a wrong value or a missing `dataset_dir`
stops the node at startup with an error that names the key.

With an experiment file, give all of the node's settings there, and none as
arguments or environment variables in the dataflow: those come first and would
override the file without a word.

| Key | Default | Meaning |
| --- | --- | --- |
| `dataset_dir` | required | The dataset directory itself: `metadata.yaml` and `episodes/` are written directly in it. Created with its parents when missing. |
| `metadata_file` | `null` | YAML file read as the initial dataset metadata ([examples/metadata.yaml](examples/metadata.yaml)) |
| `operation_type` | `"teleop"` | Stored as `operation_type`: `"teleop"` or `"rollout"` |
| `docker_image` | `null` | Stored as `model.docker_image` for rollouts |

```yaml
# The experiment file that OPENARM_CONFIG names
nodes:
  recorder:
    dataset_dir: /data/run/dataset
    operation_type: rollout
```

## Requirements

- Python 3.9 or later.
- [dora-rs](https://pypi.org/project/dora-rs/) 0.5.0 or later, and with it
  [pyarrow](https://pypi.org/project/pyarrow/): the messages are Arrow arrays
  and the tables are written as Parquet.
- [pydantic](https://pypi.org/project/pydantic/) 2 and
  [pydantic-settings](https://pypi.org/project/pydantic-settings/) 2.14 or
  later with its YAML extra, for the settings.
- [PyYAML](https://pypi.org/project/PyYAML/) 6.0 or later, for
  `metadata.yaml`.

`pip install .` installs them. The node needs no other OpenArm package: it
reads Dora messages and writes files.

## Development

```console
PYTHONPATH=src python -m pytest
ruff check src tests
```

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
