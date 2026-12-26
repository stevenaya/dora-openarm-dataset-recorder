# dora-openarm-dataset-recorder

A [Dora](https://dora-rs.ai/) node that records data as an OpenArm dataset.

## Settings

Each setting is taken from the node's arguments (`--dataset-dir /data/run/dataset`),
else its environment variables (`RECORDER_DATASET_DIR=/data/run/dataset`), else
the experiment file that `OPENARM_CONFIG` names (under `nodes:` and the node's
id in the dataflow), else the default. `dora-openarm-dataset-recorder --help`
lists the arguments. The settings are validated once at startup; an unknown
key, a wrong value or a missing `dataset_dir` stops the node with an error
naming the key.

With an experiment file, give all of the node's settings there, and none as
arguments or environment variables in the dataflow: those come first and would
override the file without a word.

```yaml
# The experiment file that OPENARM_CONFIG names
nodes:
  recorder:
    dataset_dir: /data/run/dataset
    operation_type: rollout
```

```yaml
# Or in the dataflow
- id: recorder
  path: dora-openarm-dataset-recorder
  args: --dataset-dir /data/run/dataset --operation-type rollout
```

| Key | Default | Meaning |
| --- | --- | --- |
| `dataset_dir` | required | The dataset directory itself; `metadata.yaml` and `episodes/` are written directly in it. Created with its parents if missing |
| `metadata_file` | `null` | YAML file read as the initial dataset metadata |
| `operation_type` | `"teleop"` | Recorded operation type: `"teleop"` or `"rollout"` |
| `docker_image` | `null` | Stored as `model.docker_image` for rollouts |

## Inputs

The name of an input decides what the recorder does with it. An input with any
other name stops the node at startup with an error naming it.

| Input | Written to |
| --- | --- |
| `command` | Nothing: starts, ends and annotates episodes (see Commands) |
| `arm_<side>_action`, `arm_<side>_observation` | `action/arms/<side>/state.parquet`, `obs/arms/<side>/state.parquet` |
| `<name>_<sub_name>_action`, `<name>_<sub_name>_observation` | `action/<name>/<sub_name>.parquet`, `obs/<name>/<sub_name>.parquet` |
| `table_<name>` | `tables/<name>.parquet` |
| `camera_<name>` | `cameras/<name>/<timestamp>.<encoding>` |
| `ker_metadata` | `equipment.leader.ker` in `metadata.yaml` |

`<name>` is the part before the first underscore and `<sub_name>` everything
up to `_action` or `_observation`: `lifter_elevation_action` is written to
`action/lifter/elevation.parquet`.

`metadata.yaml` lists every action and observation input under `frequencies`,
as `frequencies.action.<name>.<sub_name>` or `frequencies.obs.<name>.<sub_name>`
(`arms.<side>` for an arm), with its rate where the dataflow gives one and
`null` otherwise.

## Tables

Every Parquet file is a table with one row per message, and its columns are
what the messages carried:

1. `timestamp`, in action and observation tables only (see Timestamps).
2. The fields of the message, each with its Arrow type. A message is one
   struct. A table input holds every field. An action or observation input
   holds the fields with these names and leaves out any other, naming it once
   in the log: `qpos`, `qvel`, `qtorque`, `tmos`, `trotor`, `motor_status`,
   `bus`, `pose` and `value`. For such an input, an array that is not a struct
   is one column: `qpos` for an arm, `value` for any other; and the
   floating-point values of the message are stored as `float32`, whatever the
   sender's precision.
3. `metadata`, a struct with one entry for every key of the message's Dora
   metadata, among them `timestamp`, the send time Dora attaches to every
   message.

A column or a metadata entry that a message lacks is null in that row, and one
that first appears later is null in the earlier rows. A column or a metadata
entry whose type changes within
an episode, or a field with the name of a metadata column, is a message that
cannot be recorded (see Commands).

A data message is recorded only while an episode is active. A message observed
before the episode started is dropped, whenever it arrives: an arm observation
by when the arm read it, a camera frame by when it was taken, any other message
by when it was sent (see Timestamps), each against the `timestamp` of the
`start` command, which `metadata.yaml` holds as the episode's
`start_timestamp`, Unix nanoseconds. If both the message and the
episode carry `episode_attempt_id` and the two differ, the message is dropped.

Rollouts connect `table_policy_requests` and `table_executor_receipts`; a
teleoperation dataflow connects no `table_` input and gets no `tables/` directory.
The actions executor puts `chunk_id`, and `blended_chunk_id` while two chunks
are blended, in the metadata of its commands; the arm node passes them on, so
they are `metadata.chunk_id` and `metadata.blended_chunk_id` in the arm action
tables.

An arm action table samples the arm driver's latest dispatched command once
per state request, so it does not hold every command (see
[the architecture notes](docs/recorder-architecture.md), section 8.1).

Dataset format 0.7.0 holds these fields and every metadata entry; up to 0.6.0
an arm table held only `qpos`, `qvel`, `qtorque` and `pose`, and an arm action
table the two chunk ids as columns of their own.

## Timestamps

The timestamp of camera frames and arm observations is computed by
`source_time.py`, which is byte-identical in `dora-openarm-observer`. The
observer reports the same value as the source time of the samples it hands to
the policy, so the two can be matched exactly.

A camera's first frame selects `observation_timestamp` (when the camera
driver took the frame, as `dora-openarm-camera` gives it) if present, otherwise
`timestamp`, for that camera for the process lifetime, even before recording
starts.

The first left/right arm observation selects `observation_timestamp` if present,
otherwise `timestamp`, for both arms for the process lifetime, even before
recording starts. An arm observation without the selected field cannot be
recorded (see Commands); restart the recorder to select another field. Episode
start/cancel/completion do not reset it.
Actions use `dispatch_timestamp` when present, otherwise `timestamp`. The arm
node reports its last dispatched command on every state request, so the same
command is a row each time it arrives, with the same `timestamp`;
`metadata.observation_timestamp` tells the rows apart. The command an arm
still holds when an episode starts is recorded like any other, so an action
table may begin with rows whose `timestamp` is before the episode's
`start_timestamp`.
Observations of anything but an arm use `timestamp`.

## Commands

The `command` input uses a small lifecycle vocabulary:

- `start`, `success`, `fail`, `cancel`, `quit`
- `metadata` for dataset-level annotations

Extensible data is a JSON object in the Dora event metadata key `payload`. `start`
accepts `episode_number`, `task_index`, and an `episode` object. Completion commands
accept an `episode` object. `metadata` accepts this shape:

```json
{
  "dataset": {"evaluation": {"checkpoint": {"path": "/models/run"}}}
}
```

The legacy flat `episode_number` and `task_index` metadata on `start` remain
supported. The recorder owns `version`, `episodes`, and episode identity fields and
writes `metadata.yaml` atomically. When the dataflow declares the optional `result`
output, every command reports a JSON result containing `command`, `ok`, an optional
`episode_id`, and an error message on failure.

A data message that cannot be recorded (a table input that is not a struct, a
column whose type changes, an arm observation without the selected timestamp
field, a camera frame without `encoding`, a full disk) ends
its episode, not the recorder. The episode takes no more data and is never
saved: `result` reports `{"command": "record", "ok": false}` with the input and
the reason once, `success` and `fail` are refused with the same reason, and
`cancel` sets the episode aside. The next `start` records as usual. `quit` sets
such an episode aside as well.

`cancel` never deletes: the episode directory, with the tables assembled from
what had arrived, is moved to `orphaned/.partial-<id>.<time>` and is not in
`metadata.yaml`.

Active episodes are written under `episodes/.partial-<id>` and then published under the
final episode ID. Interrupted partial episodes and published directories missing from
`metadata.yaml` are moved to `orphaned/` on the next startup.

## Recording memory

Each table copies the values out of the incoming Dora Arrow buffers
immediately and buffers at most 512 rows, then writes a batch below
`episodes/.partial-<id>/.state-spool/`. This prevents a long episode from
retaining all transport buffers in RAM. Camera images are written as they
arrive.

Completion assembles each Parquet file one batch at a time. Staged batches are
removed after dataset metadata commits; they remain available for retry if
completion fails.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
