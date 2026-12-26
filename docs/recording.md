# How the recorder works

The recorder writes an OpenArm dataset, format 0.7.0, from the messages of a
Dora dataflow. Commands open and close episodes; while an episode is open,
every data message becomes a row of a table or a camera file of that episode.
The recorder stores what it is sent, with the times the messages carry: it
does not resample, interpolate, sort or align the inputs, and it does not judge
what they mean.

Source files:

- [`main.py`](../src/dora_openarm_dataset_recorder/main.py): the loop, the
  commands, the episode and dataset writers
- [`table_spool.py`](../src/dora_openarm_dataset_recorder/table_spool.py): the
  tables
- [`source_time.py`](../src/dora_openarm_dataset_recorder/source_time.py): the
  times of arm observations and camera frames
- [`config.py`](../src/dora_openarm_dataset_recorder/config.py),
  [`settings.py`](../src/dora_openarm_dataset_recorder/settings.py): the
  settings

## 1. Interfaces

| | Name | What |
| --- | --- | --- |
| input | `command` | Opens, closes and annotates episodes (1.1). |
| input | `arm_<side>_action`, `arm_<side>_observation` | A row of `action/arms/<side>/state.parquet` or `obs/arms/<side>/state.parquet` (1.2). |
| input | `<name>_<sub_name>_action`, `<name>_<sub_name>_observation` | A row of `action/<name>/<sub_name>.parquet` or `obs/<name>/<sub_name>.parquet` (1.2). |
| input | `camera_<name>` | A file of `cameras/<name>/` (1.3). |
| input | `table_<name>` | A row of `tables/<name>.parquet` (1.4). |
| input | `ker_metadata` | `equipment.leader.ker` in `metadata.yaml` (1.5). |
| output | `result` | The answer to each command (1.6). Optional. |

Only `command` is needed. At startup the recorder reads which inputs are wired
to it; one whose name fits none of the rows above stops it with an error that
names the input. An action or observation input that was skipped without a
word would be a file missing from every episode.

A Dora message has two parts: a value, which is an Apache Arrow array, and a
metadata dictionary. Dora adds its send time to the metadata of every message
as `timestamp` (a datetime).

### 1.1 `command` input

The first element of the value is the command, a string.

| Value | Without an open episode | With an open episode |
| --- | --- | --- |
| `start` | Opens an episode. | Refused; the open episode stays. |
| `success` | Refused. | Saves the episode with `success: true`. |
| `fail` | Refused. | Saves the episode with `success: false`. |
| `cancel` | Nothing. | Sets the episode aside; it is not in the dataset. |
| `metadata` | Merges a patch into the dataset metadata. | The same. |
| `quit` | Ends the node. | Saves the episode as it is, then ends the node. |
| anything else | Refused. | Refused. |

An episode saved by `quit` has `success: false`: no command gave it a result.

What a command carries beyond its name is a JSON object, as a string, under
the metadata key `payload`. A missing payload is an empty object. A payload
that is not a string, not valid JSON, or not an object refuses the command.

**`start`**

```json
{
  "episode_number": 12,
  "episode_attempt_id": "8d3f42f4f0c94d498cad92f50e52ca73",
  "task_index": 0,
  "episode": {"source": "rollout", "started_at": "2026-09-04T12:00:00"}
}
```

| Key | Type | Meaning |
| --- | --- | --- |
| `episode_number` | int | The id of the episode and the name of its directory. Default 0. |
| `episode_attempt_id` | string, optional | Names this attempt; data messages that name another one are not recorded (section 3). |
| `task_index` | int | Index into `tasks` of the dataset metadata. Default 0. |
| `episode` | object, optional | Annotations stored in the episode's entry of `metadata.yaml`. |

Each of the first three is read from the payload, else from the metadata of
the message beside `payload`, else it has its default. The `timestamp` of the
message, Dora's send time, is the start of the episode.

**`success`, `fail`, `quit`**

```json
{"episode": {"note": "clean grasp", "timestamp": "2026-09-04T12:00:12"}}
```

`episode` is merged into the annotations given at `start`: an object into the
object of the same key, any other value in place of the earlier one.

**`metadata`**

```json
{"dataset": {"evaluation": {"checkpoint": {"path": "/models/checkpoint"}}}}
```

`dataset` is merged the same way into the dataset metadata, and
`metadata.yaml` is written at once. `version` and `episodes` inside it are
left out; a payload with `episodes` beside `dataset` is refused. The command
needs no open episode and does not disturb one.

### 1.2 Action and observation inputs

The input name gives the file: `<name>` is the part before the first
underscore and `<sub_name>` everything up to `_action` or `_observation`.
`lifter_elevation_action` is written to `action/lifter/elevation.parquet`. An
arm is written to `arms/<side>/state.parquet`.

The value is one struct, an Arrow struct array of length one. These fields are
recorded, each when the message has it:

`qpos`, `qvel`, `qtorque`, `tmos`, `trotor`, `motor_status`, `bus`, `pose`,
`value`

A field with another name is left out, and named once in the log. An array
that is not a struct is recorded as one column: `qpos` for an arm, `value` for
any other input. For an arm, a struct with the field `new_position` is
recorded as that field alone. Floating-point values are stored as `float32`,
whatever the sender's precision.

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `observation_timestamp` | int, optional | Arm observations: when the state was read, Unix nanoseconds (section 4). |
| `dispatch_timestamp` | int, optional | Actions: when the command was dispatched, Unix nanoseconds (section 4). |
| `episode_attempt_id` | string, optional | The episode attempt the message belongs to (section 3). |
| `timestamp` | datetime | Dora's send time. |
| any other | | Stored with the rest, in the `metadata` column (section 5). |

### 1.3 Camera inputs

The value is the encoded image. Its bytes are written as they are to
`cameras/<name>/<time>.<encoding>`: `<name>` is the input name without
`camera_`, `<time>` the frame's time in Unix nanoseconds (section 4).

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `encoding` | string, required | The file extension, such as `jpeg`. |
| `observation_timestamp` | int, optional | When the frame was taken, Unix nanoseconds (section 4). |
| `timestamp` | datetime | Dora's send time. |

### 1.4 Table inputs

`table_<name>` is written to `tables/<name>.parquet`. The value is one struct;
every field is recorded, with its type and precision. The recorder does not
know what the rows mean. An array that is not a struct, or one of another
length than one, cannot be recorded (section 3).

| Metadata key | Type | Meaning |
| --- | --- | --- |
| `episode_attempt_id` | string, optional | The episode attempt the row belongs to (section 3). |
| `timestamp` | datetime | Dora's send time. |
| any other | | Stored in the `metadata` column. |

### 1.5 `ker_metadata` input

The first element of the value is a JSON object as a string. Its `fw` and `hw`
are stored in the dataset metadata, and `metadata.yaml` is written at once:

```yaml
equipment:
  leader:
    ker:
      id: OpenArmKER
      firmware_version: <fw>
      hardware_version: <hw>
```

No episode needs to be open.

### 1.6 `result` output

When the dataflow lists `result` among the recorder's outputs, each command is
answered after it is carried out or refused. The value is one JSON object as a
string:

```json
{"command": "success", "ok": true, "episode_id": "12"}
{"command": "start", "ok": false, "error": "Episode 12 already exists in dataset"}
```

| Key | Meaning |
| --- | --- |
| `command` | The command answered. |
| `ok` | Whether it was carried out. |
| `episode_id` | The episode the command opened or closed, as a string; absent when there is none. |
| `error` | Why the command was refused. |

One result answers no command: `"command": "record"` with `ok: false` tells
that a data message of the open episode could not be recorded, with the input
and the reason in `error` (section 3). It is sent once for an episode.

Without `result` among the outputs the recorder does the same and sends
nothing.

## 2. The loop

At startup the recorder:

1. reads the settings; an invalid one ends it with an error that names the key;
2. reads the initial metadata file, when one is set;
3. adds `operation_type`, the `model` or `equipment` entry of that operation
   type, and the rate of each input (6.3);
4. checks the names of its inputs (section 1);
5. opens the dataset directory: an existing `metadata.yaml` is read and
   checked against the initial metadata (6.4), and directories an earlier
   process left unfinished are moved aside (section 7).

A thread then reads the node's events into a queue, in the order they arrive,
and the loop takes them from it one by one. Saving an episode takes a while;
without the thread nothing would read the node meanwhile, and the messages
that arrive, the next `start` among them, would be dropped.

For each message, by its input:

- **`command`**: carried out or refused (section 3), then answered on
  `result`. After `quit` the loop ends.
- **`ker_metadata`**: stored (1.5).
- **Any other input**: its time is worked out (section 4), also outside an
  episode. If the message belongs to the open episode (section 3), it becomes
  a row or a camera file.

Events that are not inputs are passed over. The loop ends with `quit` or when
the dataflow stops; the thread is stopped before the process exits.

## 3. Episodes

At most one episode is open. `start` opens it:

1. the payload gives its number, attempt id, task and annotations (1.1);
2. the number may not be the id of an episode in `metadata.yaml`, and neither
   `episodes/<number>` nor `episodes/.partial-<number>` may exist: nothing is
   ever overwritten;
3. `episodes/.partial-<number>` is created.

A `start` that fails any of these is refused and leaves nothing behind.

**What belongs to the episode.** One rule holds for every data input:

```text
no episode is open                                     -> not recorded
observed before the start command was sent             -> not recorded
message and episode both name an episode attempt,
  and the two differ                                   -> not recorded
otherwise                                              -> recorded
```

A message is observed at its time of section 4: when the state was read, when
the frame was taken, or, for any other message, when it was sent. The start is
the send time of the `start` command, stored as the episode's
`start_timestamp`. So a message that was on its way when the episode started
is left out, whenever it arrives. A message or a `start` without the time is
not compared.

A sender whose messages can arrive after their episode has ended puts
`episode_attempt_id` in the metadata; such a message never enters another
episode. A message without one belongs to the episode that is open when it
arrives.

**`success` and `fail`** save the episode:

1. the annotations of the command are merged into those of `start`, and the
   recorder sets `id`, `success`, `task_index`, `episode_attempt_id` and
   `start_timestamp` last;
2. each table is assembled into its Parquet file (section 5);
3. `.partial-<number>` is renamed to `<number>`;
4. `metadata.yaml` is written with the new entry (6.2).

If a step fails, the ones before it are undone: the directory has its partial
name again, the entry is not in `metadata.yaml`, and the episode stays open.
The command is answered with `ok: false` and may be sent again, or `cancel`.

**`cancel`** assembles the tables from what had arrived and moves the
directory to `orphaned/.partial-<number>.<time>`. The episode is not in
`metadata.yaml`. Nothing is deleted. Use `fail` for a failure that should be
in the dataset.

**`quit`** saves an open episode with the result it has, `success: false`,
and ends the node.

**A message that cannot be recorded** ends its episode, not the recorder.
Such a message is:

- a table input that is not one struct;
- a column or a metadata entry whose type changes within the episode, or a
  field named `metadata` (section 5);
- an arm observation or a camera frame without the time field selected for it
  (section 4);
- a camera frame without `encoding`;
- a write that fails, such as on a full disk.

From then on the episode takes no more data. `result` reports
`{"command": "record", "ok": false}` with the input and the reason, once.
`success` and `fail` are refused with the same reason, `cancel` sets the
episode aside, and `quit` sets it aside and ends the node. The next `start`
records as usual.

A metadata entry whose type changes is found when its rows are staged: every
512 rows, or by the command that ends the episode. In the second case that
command's own result carries the reason.

The recorder does not choose the next episode number: whoever sends `start`
does.

## 4. Times

All times are Unix nanoseconds, as the messages carry them. A datetime, which
is how Dora gives its send time, is converted. The recorder corrects no clock.

| Message | Its time |
| --- | --- |
| arm observation | `observation_timestamp` or `timestamp`, as selected |
| camera frame | `observation_timestamp` or `timestamp`, as selected for that camera |
| action | `dispatch_timestamp` when the message has it, else `timestamp` |
| any other observation | `timestamp` |
| table input | `timestamp`; it decides only what belongs to the episode |

**Selection.** The first observation of either arm selects the field for both
arms: `observation_timestamp` when that message has it, `timestamp`
otherwise. Each camera selects its own with its first frame. A selection holds
for the life of the process, is made also outside an episode, and is printed
once in the log. A later message without the selected field cannot be
recorded (section 3); the recorder is restarted to select another field.
[`source_time.py`](../src/dora_openarm_dataset_recorder/source_time.py) makes
the selection.

**Where the time goes.** The time of an action or observation is the
`timestamp` column of its row. The time of a camera frame is its file name. A
table input has no `timestamp` column; like every table it holds Dora's send
time as `metadata.timestamp`.

**Actions.** An action is timed by the dispatch of its command, and what
belongs to the episode is decided by when the message was sent. The two can
differ:

- An input that delivers the same command again gives a row each time. The
  rows of one command have the same `timestamp`; their metadata tells them
  apart. A reader that wants each command once keeps the first row of each
  `timestamp`.
- A command dispatched before the episode started and delivered after it is
  recorded. An action table may therefore begin with rows whose `timestamp`
  is before the episode's `start_timestamp`; the first row with a later
  `timestamp` is the first command dispatched in the episode.

## 5. Tables

Every Parquet file of an episode is a table with one row per message. The
messages give the columns:

1. `timestamp`, `timestamp[ns]`, in action and observation tables (section 4).
2. The fields of the message, each with its Arrow type, in the order they
   first appear. Action and observation tables hold the fields of 1.2, as
   `float32`; a table input holds every field as it is.
3. `metadata`, a struct with one entry for every key of the message's
   metadata. Every table has `metadata.timestamp`, Dora's send time.

- A column or a metadata entry that a message lacks is null in that row. One
  that first appears in a later message is null in the earlier rows.
- A column or an entry that so far had only nulls takes its type from the
  first message that gives it one.
- A column or an entry whose type changes within an episode cannot be
  recorded, and neither can a message with a field named `metadata`, or with
  a field named `timestamp` in a table that has the `timestamp` column
  (section 3).
- An input without a message in the episode has no file.

**Memory.** A row is the Arrow data of its message, copied out at once, so the
transport buffer of the message is free again. A table keeps at most 512 rows
in memory, then writes them as a batch under
`episodes/.partial-<number>/.state-spool/`. Saving the episode assembles each
Parquet file from its batches, one batch at a time, giving a batch the columns
it lacks. The batches are removed once `metadata.yaml` holds the episode. A
long episode therefore takes no more memory than a short one. Camera frames
are written as they arrive and are never kept.

## 6. The dataset on disk

### 6.1 Layout

```text
<dataset_dir>/
|-- metadata.yaml
|-- episodes/
|   |-- 0/
|   |   |-- action/
|   |   |   |-- arms/
|   |   |   |   |-- left/state.parquet
|   |   |   |   `-- right/state.parquet
|   |   |   `-- lifter/elevation.parquet
|   |   |-- obs/
|   |   |   |-- arms/
|   |   |   |   |-- left/state.parquet
|   |   |   |   `-- right/state.parquet
|   |   |   `-- lifter/elevation.parquet
|   |   |-- cameras/
|   |   |   |-- ceiling/<time>.jpeg
|   |   |   `-- wrist_right/<time>.jpeg
|   |   `-- tables/
|   |       |-- executor_receipts.parquet
|   |       `-- policy_requests.parquet
|   `-- 1/
`-- orphaned/
    |-- .partial-2.<time>/
    `-- 3.<time>/
```

A file or a camera directory exists when its input delivered a message in the
episode; `tables/` exists when a table input did. While an episode is open its
directory is `episodes/.partial-<number>`. The partial and the final directory
have the same parent, so the rename that saves the episode is one step of the
file system.

### 6.2 `metadata.yaml`

```yaml
version: 0.7.0
location: Lab
operator: Tester
operation_type: rollout
tasks:
  - prompt: Pick a spoon.
model:
  docker_image: registry/model:1
evaluation:
  checkpoint:
    path: /models/checkpoint
frequencies:
  action:
    arms:
      right: 250.0
      left: 250.0
    vr:
      right: null
  obs:
    arms:
      right: 250.0
      left: 250.0
  cameras:
    ceiling: 30.303030303030305
episodes:
  - id: "12"
    success: true
    task_index: 0
    episode_attempt_id: 8d3f42f4f0c94d498cad92f50e52ca73
    start_timestamp: 1788523200000000000
    source: rollout
    started_at: "2026-09-04T12:00:00"
    note: clean grasp
```

The recorder is the only writer of the file. It sets, and no payload can
change:

- `version`, the dataset format, and `episodes`;
- in each episode: `id` (the episode number as a string), `success`,
  `task_index`, `episode_attempt_id` when `start` gave one, and
  `start_timestamp` when `start` carried its send time.

Everything else comes from the initial metadata file, the settings, `metadata`
commands, `ker_metadata` and the annotations of the episode commands, and has
no fixed shape.

The file is written whole to `metadata.yaml.tmp` and put in place with one
rename, so a reader never sees half of it. It is first written by the first
`metadata` command, `ker_metadata` message or saved episode. When a write
fails, the metadata in memory is as before it.

### 6.3 Rates

`frequencies` lists every action and observation input, as
`frequencies.<action|obs>.<name>.<sub_name>` (`arms.<side>` for an arm), and
the cameras whose rate is known, as `frequencies.cameras.<name>`.

A rate is read from the dataflow, not measured. From the node an input comes
from, the recorder follows the input that drives that output (`publish_tick`,
the request input of the output, `tick`, `request_state` or
`request_position`), from node to node, until it reaches a Dora timer:

```text
dora/timer/millis/4  -> 250.0
dora/timer/millis/33 -> 30.303030303030305
dora/timer/secs/1    -> 1.0
```

An action or observation input whose path reaches no timer is listed with
`null`: its messages are recorded all the same. Table inputs have no entry.

The rate found is that of the node, given to each of its outputs. A node may
send one output at each tick and another whenever something arrives, such as
a frame from a device: the second is listed with the rate of the tick, which
is not its own. The rows of a stream carry its times; the rate in
`frequencies` is what the dataflow says.

### 6.4 Recording into an existing dataset

When `dataset_dir` holds a `metadata.yaml`, the recorder goes on with it:

- its episodes are kept, and their ids are taken;
- every value that both it and the initial metadata give must be equal;
  otherwise the recorder stops at startup and names each differing key with
  both values, so a dataset is not continued under another location, task or
  equipment;
- entries that only it holds, such as those added by commands, are kept, and
  entries that only the initial metadata holds are added.

`version` and `episodes` take no part in the comparison.

### 6.5 Earlier formats

The recorder writes 0.7.0 and does not rewrite the episodes a dataset already
holds, so one dataset can hold episodes of several formats.

| Format | What an episode holds |
| --- | --- |
| 0.7.0 | Every recorded field and the `metadata` column, as described here. |
| 0.6.0 | Arm tables with `qpos`, `qvel`, `qtorque` and `pose` only; `chunk_id` and `blended_chunk_id` as columns of the arm action tables; `tables/`; no `metadata` column. |
| 0.5.0 | As 0.6.0, with `policy/chunks.parquet` in place of `tables/`. |
| 0.4.0 | As 0.5.0, without the chunk columns and without `policy/`. |

## 7. Interruptions

A process that is killed runs no cleanup. It can leave an
`episodes/.partial-<number>`, or, when it was killed between the rename and
the writing of `metadata.yaml`, an `episodes/<number>` that `metadata.yaml`
does not list. At its next startup the recorder moves both to

```text
orphaned/<name>.<YYYYmmdd-HHMMSS>[.<n>]
```

and prints where. A directory that `metadata.yaml` lists is never moved. What
is under `orphaned/`, from an interruption or a `cancel`, is kept for looking
at: the recorder never reads it back. The batches of an interrupted episode
are still under its `.state-spool/`, not assembled.

## 8. Edge cases

- **`start` while an episode is open** is refused; the open episode goes on.
- **`success` or `fail` without an open episode** is refused.
- **An episode number that is taken**, in `metadata.yaml` or by a directory,
  refuses `start`.
- **A data message between episodes** is not recorded, and neither is one
  observed before the `start` was sent, even when it arrives after it.
- **The first arm observation or camera frame** selects its time field also
  when no episode is open.
- **A message without any time**: an observation or action with neither the
  field of its kind nor `timestamp` cannot be recorded.
- **Fields outside the recorded ones** in an action or observation are left
  out and named once in the log; a table input keeps them.
- **A `metadata` payload that names `episodes`** is refused: the episodes are
  the recorder's.
- **Saving that fails** leaves the episode open and unsaved; the command may
  be repeated.
- **`quit` with an episode that cannot be saved** sets the episode aside and
  ends the node.
- **A dataset directory that does not exist** is created, with its parents.
- **Settings are fixed for the life of the process.**
