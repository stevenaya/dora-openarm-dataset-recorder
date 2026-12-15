# dora-openarm-dataset-recorder

A [Dora](https://dora-rs.ai/) node that records data as an OpenArm dataset.

## Settings

All settings come from one environment variable, `RECORDER`, holding a JSON
object. There are no command-line flags and no per-setting environment
variables. An unknown key, a wrong type (values are not converted) or a
missing `dataset_dir` stops the node at startup with an error that names
`RECORDER` and the key.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataset_dir` | str | required | The dataset directory itself; `metadata.yaml` and `episodes/` are written directly in it. Created with its parents if missing |
| `metadata_file` | str or null | `null` | YAML file read as the initial dataset metadata |
| `operation_type` | `"teleop"` or `"rollout"` | `"teleop"` | Recorded operation type |
| `docker_image` | str or null | `null` | Stored as `model.docker_image` for rollouts |

```sh
export RECORDER='{"dataset_dir": "/data/run/dataset", "operation_type": "rollout"}'
```

## Timestamps

The timestamp of camera frames and arm observations is computed by
`source_time.py`, which is byte-identical in `dora-openarm-observer`. The
observer reports the same value as the source time of the samples it hands to
the policy, so the two can be matched exactly.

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

Dataset format 0.5.0 adds nullable `chunk_id` and `blended_chunk_id` columns to action
Parquet files, plus `policy/chunks.parquet`. Episode files written by 0.4.0 remain valid;
readers should treat absent chunk columns as null.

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
Policy chunks and their execution metadata still accumulate until episode end;
this change bounds the high-frequency state buffers, not every episode structure.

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
