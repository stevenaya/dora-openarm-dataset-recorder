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

## Timestamps

The timestamp of camera frames and arm observations is computed by
`source_time.py`, which is byte-identical in `dora-openarm-observer`. The
observer reports the same value as the source time of the samples it hands to
the policy, so the two can be matched exactly.

A camera's first recorded frame selects `observation_timestamp` (when the camera
driver took the frame, as `dora-openarm-camera` gives it) if present, otherwise
`timestamp`, for that camera for the process lifetime.

The first left/right arm observation selects `observation_timestamp` if present,
otherwise `timestamp`, for both arms for the process lifetime, even before
recording starts. The selected field must remain present; restart the recorder
to select another field. Episode start/cancel/completion do not reset it.
Arm actions use `dispatch_timestamp` when present, otherwise the source
`timestamp` used by legacy and MuJoCo outputs. This selected time is stored and
used for per-input, per-episode deduplication. Cameras and lifter inputs keep
using `timestamp`; observation-field selection is independent.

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

Active episodes are written under `episodes/.partial-<id>` and then published under the
final episode ID. Interrupted partial episodes and published directories missing from
`metadata.yaml` are moved to `orphaned/` on the next startup. Repeated arm action
snapshots are deduplicated per input and episode using the selected action time.

Action Parquet files have nullable `chunk_id` and `blended_chunk_id` columns (since
dataset format 0.5.0). Episode files written by 0.4.0 remain valid; readers should treat
absent chunk columns as null. An action file samples the arm driver's latest dispatched
command once per state request, so it does not hold every command (see
[the architecture notes](docs/recorder-architecture.md), section 8.1).

## Table inputs

Every input named `table_<name>` becomes `episodes/<id>/tables/<name>.parquet`: one
message is one row, and the columns are exactly the fields of the messages. The recorder
knows nothing about their meaning. A message must be one struct; a field missing from a
message is null in that row, and a field whose type changes stops the recorder. Rollouts
connect `table_policy_requests` and `table_executor_receipts`; a teleoperation dataflow
connects none and gets no `tables/` directory.

A data message is recorded only while an episode is active. If both the message and the
episode carry `episode_attempt_id` and the two differ, the message is dropped.

Dataset format 0.6.0 replaces the 0.5.0 `policy/chunks.parquet` with these tables.

## Recording memory

The live recorder copies the small arm/lifter numeric fields out of incoming Dora
Arrow buffers immediately. Each state stream buffers at most 512 rows, then writes
a batch below `episodes/.partial-<id>/.state-spool/`. This prevents a long episode
from retaining all transport buffers in RAM. Camera images continue to be written
as they arrive.

Completion assembles the same `state.parquet` / `elevation.parquet` files one batch
at a time. Staged batches are removed after dataset metadata commits; they remain
available for retry if completion fails. Cancellation removes the partial episode,
including staged batches. This does not change the dataset schema or timestamps.
Table rows are staged the same way, in batches of 64.

## Legacy evaluation metadata

Runtime commands no longer patch historical episodes. Convert an older rollout that has
`eval_metadata.yaml` or episodes without `source` once before resuming it:

```bash
uv run dora-openarm-migrate-eval-metadata --dataset-dir /path/to/dataset
```

Add `--dry-run` to inspect the decisions first. The command backs up `metadata.yaml`,
merges checkpoint and episode annotations while keeping recorder identities authoritative,
adds `source: rollout` where needed, and archives the old `eval_metadata.yaml`.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
