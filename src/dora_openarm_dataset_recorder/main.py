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

"""Node to record data from OpenArm and cameras as OpenArm dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
import copy
import dora
import json
import os
import pathlib
import pyarrow as pa
import queue
import shutil
import threading
import yaml

from .config import RecorderConfig
from .settings import SettingsUnusable, load
from .source_time import SourceTime, to_ns
from .table_spool import BadMessage, TableSpool


@dataclass
class Episode:
    """Episode related data."""

    number: int = 0
    attempt_id: str | None = None
    # When the command that started the episode was sent, Unix nanoseconds;
    # None when the command does not tell.
    start_timestamp: int | None = None
    success: bool = False
    task_index: int = 0
    metadata: dict = field(default_factory=dict)
    # Why the episode can no longer be saved: the first message that could
    # not be recorded. Such an episode takes no more data and can only be
    # cancelled.
    error: str | None = None


def move_to_orphaned(dataset_directory, path):
    """Move an episode directory aside, under ``orphaned/``, and return where."""
    orphaned_directory = dataset_directory / "orphaned"
    orphaned_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = orphaned_directory / f"{path.name}.{timestamp}"
    suffix = 1
    while destination.exists():
        destination = orphaned_directory / f"{path.name}.{timestamp}.{suffix}"
        suffix += 1
    shutil.move(str(path), destination)
    return destination


# The fields of an action or an observation: those of the arm node's state,
# the pose of an end effector, and the one value of any other device. A field
# with another name is not recorded; a table input holds whatever it is sent.
STATE_FIELDS = frozenset(
    {
        "qpos",
        "qvel",
        "qtorque",
        "tmos",
        "trotor",
        "motor_status",
        "bus",
        "pose",
        "value",
    }
)


def state_output(input_id):
    """Return where a state input is written and how its bare arrays are named.

    ``<name>_<sub_name>_<action|observation>`` is written to
    ``<action|obs>/<name>/<sub_name>.parquet`` and a message that is a bare
    array, not a struct, is its ``value`` column. The arms keep the place and
    the name they had before this rule: ``arm_<side>_<action|observation>`` is
    written to ``<action|obs>/arms/<side>/state.parquet`` and a bare array is
    ``qpos``. Any other input name gives None.
    """
    name, _, kind = input_id.rpartition("_")
    device, _, part = name.partition("_")
    if kind not in ("action", "observation") or not device or not part:
        return None
    directory = pathlib.Path("action" if kind == "action" else "obs")
    if device == "arm":
        return directory / "arms" / part / "state.parquet", "qpos"
    return directory / device / f"{part}.parquet", "value"


def _recorded(input_id):
    """Whether the recorder does something with an input of this name."""
    return (
        input_id in ("command", "ker_metadata")
        or input_id.startswith(("camera_", "table_"))
        or state_output(input_id) is not None
    )


class EpisodeWriter:
    """Writer an episode."""

    def __init__(self, directory, episode):
        """Initialize variables."""
        self._directory = directory
        self._episode = episode
        episodes_directory = self._directory / "episodes"
        self._base_directory = episodes_directory / f".partial-{self._episode.number}"
        self._final_directory = episodes_directory / str(self._episode.number)
        self._base_directory.mkdir(parents=True)
        self._published = False
        self._spools = {}

    def write_row(self, output, input_id, value, metadata, **options):
        """Add one message of an input to the table at ``output`` in the episode."""
        spool = self._spools.get(output)
        if spool is None:
            spool = TableSpool(
                self._base_directory / ".state-spool" / input_id, input_id
            )
            self._spools[output] = spool
        spool.append(value, metadata, **options)

    def write_camera_image(self, name, image, timestamp, format):
        """Write an image from a camera."""
        output_path = self._base_directory / "cameras" / name / f"{timestamp}.{format}"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as output:
            # Using pa.PythonFile here is for zero-copy. We can't
            # write pa.Buffer data to Python's IO directory. If we use
            # Python's IO, we need to copy data in pa.Buffer as
            # Python's bytes. We want to avoid it.
            with pa.PythonFile(output) as pa_output:
                pa_output.write(image.buffers()[1])

    def finish(self):
        """Write all pending data and publish the completed episode directory."""
        for output, spool in self._spools.items():
            spool.write_to(self._base_directory / output)
        os.replace(self._base_directory, self._final_directory)
        self._published = True

    def discard_state_spool(self):
        """Remove staged batches only after the dataset metadata has committed."""
        shutil.rmtree(self._final_directory / ".state-spool", ignore_errors=True)

    def cancel(self):
        """Set this episode aside under ``orphaned/`` with what it has recorded."""
        assembled = True
        for output, spool in self._spools.items():
            try:
                spool.write_to(self._base_directory / output)
            except (ValueError, OSError) as error:
                # Its staged batches stay under .state-spool.
                assembled = False
                print(f"Cancelled episode: {output} not assembled: {error}", flush=True)
        if assembled:
            shutil.rmtree(self._base_directory / ".state-spool", ignore_errors=True)
        destination = move_to_orphaned(self._directory, self._base_directory)
        print(f"Cancelled episode kept at {destination}", flush=True)

    def rollback_publish(self):
        """Restore a published directory when the metadata commit fails."""
        if self._published and self._final_directory.exists():
            os.replace(self._final_directory, self._base_directory)
            self._published = False


class DatasetWriter:
    """Write a dataset."""

    _VERSION = "0.7.0"
    _RESERVED_ROOT_FIELDS = {"version", "episodes"}

    def __init__(self, dataset_dir, metadata):
        """Open or create the dataset in the given dataset directory."""
        self._metadata = copy.deepcopy(metadata or {})
        self._base_directory = pathlib.Path(dataset_dir)
        self._episode_results = []
        if self._base_directory.exists():
            existing = self._read_existing_metadata()
            if existing is not None:
                mismatched = _metadata_mismatches(
                    self._metadata,
                    existing,
                    ignored=self._RESERVED_ROOT_FIELDS,
                )
                if mismatched:
                    raise ValueError(
                        f"Existing dataset metadata does not match: {self._base_directory / 'metadata.yaml'}\n"
                        + "\n".join(
                            f"  {path}: existing={values[0]!r}, current={values[1]!r}"
                            for path, values in mismatched.items()
                        )
                    )
                preserved = {
                    key: value
                    for key, value in existing.items()
                    if key not in self._RESERVED_ROOT_FIELDS
                }
                _deep_merge(preserved, self._metadata)
                self._metadata = preserved
        else:
            self._base_directory.mkdir(parents=True)

        self._quarantine_incomplete_episodes()

        for field_name in self._RESERVED_ROOT_FIELDS:
            self._metadata.pop(field_name, None)

    def create_episode_writer(self, episode):
        """Create a writer for the given episode."""
        episode_id = str(episode.number)
        if episode_id in {result["id"] for result in self._episode_results}:
            raise ValueError(f"Episode {episode_id} already exists in dataset")
        episode_directory = self._base_directory / "episodes" / episode_id
        partial_directory = self._base_directory / "episodes" / f".partial-{episode_id}"
        if episode_directory.exists():
            raise ValueError(f"Episode directory already exists: {episode_directory}")
        if partial_directory.exists():
            raise ValueError(
                f"Partial episode directory already exists: {partial_directory}"
            )
        return EpisodeWriter(self._base_directory, episode)

    def finish_episode(self, episode, metadata=None, writer=None):
        """Publish an episode and add its result to metadata."""
        result = copy.deepcopy(episode.metadata)
        _deep_merge(result, metadata or {})
        result.update(
            id=str(episode.number),
            success=episode.success,
            task_index=episode.task_index,
        )
        if episode.attempt_id is not None:
            result["episode_attempt_id"] = episode.attempt_id
        if episode.start_timestamp is not None:
            result["start_timestamp"] = episode.start_timestamp
        self._episode_results.append(result)
        try:
            if writer is not None:
                writer.finish()
            self._write_metadata_file()
        except Exception:
            self._episode_results.pop()
            if writer is not None:
                writer.rollback_publish()
            raise
        if writer is not None:
            writer.discard_state_spool()

    def update_metadata(self, payload):
        """Merge dataset metadata from a command payload."""
        if "episodes" in payload:
            raise ValueError("a metadata command cannot change the episodes")
        dataset_patch = payload.get("dataset", {})
        if not isinstance(dataset_patch, dict):
            raise ValueError("metadata payload 'dataset' must be an object")
        dataset_patch = {
            key: value
            for key, value in dataset_patch.items()
            if key not in self._RESERVED_ROOT_FIELDS
        }
        updated_metadata = copy.deepcopy(self._metadata)
        _deep_merge(updated_metadata, dataset_patch)
        previous_metadata = self._metadata
        self._metadata = updated_metadata
        try:
            self._write_metadata_file()
        except Exception:
            self._metadata = previous_metadata
            raise

    def _quarantine_incomplete_episodes(self):
        """Move interrupted or uncommitted episode directories aside."""
        episodes_directory = self._base_directory / "episodes"
        if not episodes_directory.exists():
            return
        recorded_ids = {str(result["id"]) for result in self._episode_results}
        incomplete_directories = sorted(
            path
            for path in episodes_directory.iterdir()
            if path.is_dir()
            and (
                path.name.startswith(".partial-")
                or (path.name.isdigit() and path.name not in recorded_ids)
            )
        )
        if not incomplete_directories:
            return
        for incomplete_directory in incomplete_directories:
            destination = move_to_orphaned(self._base_directory, incomplete_directory)
            print(f"Quarantined interrupted episode: {destination}")

    def set_leader_ker_metadata(self, ker_metadata):
        """Record KER leader device metadata under equipment.leader.ker."""
        equipment = self._metadata.setdefault("equipment", {})
        leader = equipment.setdefault("leader", {})
        ker = leader.setdefault("ker", {})
        ker["id"] = "OpenArmKER"
        ker["firmware_version"] = ker_metadata.get("fw")
        ker["hardware_version"] = ker_metadata.get("hw")
        self._write_metadata_file()

    def _write_metadata_file(self):
        metadata = copy.deepcopy(self._metadata)
        metadata["version"] = self._VERSION
        metadata["episodes"] = self._episode_results
        output_path = self._base_directory / "metadata.yaml"
        temporary_path = output_path.with_suffix(".yaml.tmp")
        with open(temporary_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                metadata,
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )
        os.replace(temporary_path, output_path)

    def _read_existing_metadata(self):
        metadata_path = self._base_directory / "metadata.yaml"
        if not metadata_path.exists():
            return None
        with open(metadata_path, encoding="utf-8") as f:
            existing_metadata = yaml.safe_load(f) or {}
        self._episode_results = existing_metadata.get("episodes", [])
        return existing_metadata


def _deep_merge(target, patch):
    """Recursively merge a mapping into another mapping."""
    if not isinstance(patch, dict):
        raise ValueError("metadata patch must be an object")
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _metadata_mismatches(expected, existing, *, ignored=frozenset(), prefix=""):
    """Find conflicting leaves while allowing extra fields in existing metadata."""
    mismatches = {}
    for key, expected_value in expected.items():
        if key in ignored or key not in existing:
            continue
        path = f"{prefix}.{key}" if prefix else key
        existing_value = existing[key]
        if isinstance(expected_value, dict) and isinstance(existing_value, dict):
            mismatches.update(
                _metadata_mismatches(
                    expected_value,
                    existing_value,
                    prefix=path,
                )
            )
        elif expected_value != existing_value:
            mismatches[path] = (existing_value, expected_value)
    return mismatches


def _sample_time(event, source_time):
    """Return when what a data message tells was observed, Unix nanoseconds.

    An arm observation and a camera frame have their source time (see
    source_time.py); any other message has the time it was sent, and None
    when it carries none.
    """
    event_id, metadata = event["id"], event["metadata"]
    if event_id.startswith("arm_") and event_id.endswith("_observation"):
        return source_time.joint_state(event_id, metadata)
    if event_id.startswith("camera_"):
        return source_time.camera(event_id, metadata)
    timestamp = metadata.get("timestamp")
    return None if timestamp is None else to_ns(timestamp)


def _in_episode(episode, metadata, sample_time):
    """Whether a data message belongs to the open episode.

    Nothing is recorded between episodes. A message observed before the
    episode started is not of the episode, whenever it arrives; a message or
    an episode without the time is not compared. A message that names an
    episode attempt must name the open one, so a late message of the previous
    episode is not mixed in; messages or episodes without an attempt ID are
    not compared.
    """
    if episode is None:
        return False
    if (
        sample_time is not None
        and episode.start_timestamp is not None
        and sample_time < episode.start_timestamp
    ):
        return False
    attempt = metadata.get("episode_attempt_id")
    return (
        episode.attempt_id is None or attempt is None or attempt == episode.attempt_id
    )


def parse_command_payload(metadata):
    """Parse the optional JSON object carried in Dora event metadata."""
    payload = metadata.get("payload")
    if payload is None:
        return {}
    if not isinstance(payload, str):
        raise ValueError("command metadata payload must be a JSON string")
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError("command metadata payload must be valid JSON") from error
    if not isinstance(parsed, dict):
        raise ValueError("command metadata payload must be a JSON object")
    return parsed


def _send_command_result(node, command, ok, episode_id=None, error=None):
    """Report whether a recorder command completed successfully."""
    outputs = node.node_config().get("outputs", [])
    if "result" not in outputs:
        return
    result = {"command": command, "ok": ok}
    if episode_id is not None:
        result["episode_id"] = str(episode_id)
    if error:
        result["error"] = str(error)
    node.send_output(
        "result",
        pa.array([json.dumps(result, ensure_ascii=True, separators=(",", ":"))]),
    )


class FrequencyDetector:
    """Detect frequency of an input."""

    def __init__(self, configs):
        """Initialize with node configurations."""
        self._configs = configs

    def detect(self, input):
        """Detect frequency of the given input."""
        if isinstance(input, dict):
            input = input["source"]
        node_id, name = input.split("/", 1)
        for config in self._configs:
            if config["id"] != node_id:
                continue
            inputs = config["inputs"]
            request = {
                "commanded_position": "request_state",
                "latest_command": "request_command",
                "state": "request_state",
                "position": "request_position",
            }.get(name)
            next_input = (
                inputs.get("publish_tick")
                or inputs.get(request)
                or inputs.get("tick")
                or inputs.get("request_state")
                or inputs.get("request_position")
            )
            if next_input is None:
                continue
            if next_input.startswith("dora/timer/"):
                unit, value = next_input.split("/")[2:4]
                if unit == "secs":
                    return 1.0 / int(value)
                elif unit == "millis":
                    return 1_000.0 / int(value)
                else:
                    return None
            else:
                return self.detect(next_input)


class EventReader:
    """Read events from a node on a background thread.

    Writing an episode blocks the main loop for a while. If nobody reads
    the node meanwhile, its event channel fills up and dora drops the
    inputs that arrive, including the next `start` command. This keeps
    reading and queues the events in the order they arrived.

    Call `finish()` before exiting. Python crashes with SIGSEGV if it
    shuts down while the thread is still inside the node.
    """

    _END = object()
    _TIMEOUT = 0.1

    def __init__(self, node):
        """Start reading events from the given node."""
        self._events = queue.Queue()
        self._error = None
        self._finishing = threading.Event()
        self._thread = threading.Thread(
            target=self._read, args=(node,), name="event-reader", daemon=True
        )
        self._thread.start()

    def __iter__(self):
        """Yield the read events until the node has no more events."""
        while True:
            event = self._events.get()
            if event is self._END:
                break
            yield event
        if self._error is not None:
            raise self._error

    def finish(self):
        """Stop reading events and wait for the thread to end."""
        self._finishing.set()
        self._thread.join()

    def _read(self, node):
        try:
            while not self._finishing.is_set():
                # Wait with a timeout to check _finishing regularly. This
                # returns an ERROR event on timeout; it's ignored like any
                # other non-INPUT event.
                event = node.next(timeout=self._TIMEOUT)
                if event is None:
                    break
                self._events.put(event)
        except BaseException as error:
            self._error = error
        finally:
            self._events.put(self._END)


def _collect_dynamic_metadata(metadata, settings, node):
    metadata["operation_type"] = settings.operation_type
    if settings.operation_type == "teleop":
        if "equipment" not in metadata:
            metadata["equipment"] = {}
        if "embodiments" not in metadata["equipment"]:
            metadata["equipment"]["embodiments"] = {}
        # equipment.leader.ker is filled at runtime from the KER node's
        # metadata reply (see main()'s "ker_metadata" handling).
    elif settings.operation_type == "rollout":
        if "model" not in metadata:
            metadata["model"] = {}
        if settings.docker_image:
            metadata["model"]["docker_image"] = settings.docker_image

    metadata["frequencies"] = {
        "action": {
            "arms": {},
        },
        "obs": {
            "arms": {},
        },
        "cameras": {},
    }
    frequency_detector = FrequencyDetector(node.dataflow_descriptor()["nodes"])
    # Every action and observation input is listed, so that the metadata
    # names the streams of the dataset; one whose rate the dataflow does not
    # give has none.
    for name, input in node.node_config()["inputs"].items():
        frequency = frequency_detector.detect(input)
        output = state_output(name)
        if output is not None:
            # action/arms/right/state.parquet -> action, arms, right
            # action/vr/right.parquet -> action, vr, right
            type, device, part = output[0].with_suffix("").parts[:3]
            metadata["frequencies"][type].setdefault(device, {})[part] = frequency
        elif name.startswith("camera_") and frequency:
            # camera_wrist_right -> wrist_right
            camera_name = name.removeprefix("camera_")
            metadata["frequencies"]["cameras"][camera_name] = frequency


def main(args=None):
    """Collect data and record them.

    ``args``: the command line, sys.argv by default.
    """
    try:
        settings = load(RecorderConfig, args)
    except SettingsUnusable as error:
        raise SystemExit(str(error)) from None

    node = dora.Node()
    if settings.metadata_file is None:
        metadata = {}
    else:
        with open(settings.metadata_file, encoding="utf-8") as f:
            metadata = yaml.safe_load(f) or {}
    _collect_dynamic_metadata(metadata, settings, node)
    unknown = sorted(
        name for name in node.node_config()["inputs"] if not _recorded(name)
    )
    if unknown:
        raise SystemExit(
            f"Inputs the recorder does not record: {', '.join(unknown)}. A state "
            "input is named <name>_<sub_name>_action or <name>_<sub_name>_observation."
        )
    dataset_writer = DatasetWriter(settings.dataset_dir, metadata)
    event_reader = EventReader(node)
    try:
        _record_events(event_reader, dataset_writer, node)
    finally:
        event_reader.finish()


class Recording:
    """The episode being recorded, if there is one, and the commands on it."""

    def __init__(self, dataset_writer):
        """Start with no episode."""
        self._dataset_writer = dataset_writer
        self.episode = None
        self.writer = None
        self.quitting = False

    def run(self, command, metadata):
        """Carry out one command; a command that is refused raises."""
        payload = parse_command_payload(metadata)
        if command == "start":
            self._start(payload, metadata)
        elif command in ("success", "fail"):
            if self.episode is None:
                raise ValueError("no episode is active")
            self.episode.success = command == "success"
            self._finish(payload)
        elif command == "cancel":
            if self.episode is not None:
                self.writer.cancel()
                self.episode = self.writer = None
        elif command == "metadata":
            self._dataset_writer.update_metadata(payload)
        elif command == "quit":
            if self.episode is not None and self.episode.error is not None:
                self.quitting = True
                self.writer.cancel()
            if self.episode is not None:
                self._finish(payload)
            self.quitting = True
        else:
            raise ValueError("unknown command")

    def refuse(self, error):
        """Close the episode to more data: a message of it could not be recorded."""
        self.episode.error = str(error)

    def _start(self, payload, metadata):
        if self.episode is not None:
            raise ValueError("an episode is already active")
        episode = Episode()
        episode.number = payload.get(
            "episode_number", metadata.get("episode_number", 0)
        )
        episode.attempt_id = payload.get(
            "episode_attempt_id", metadata.get("episode_attempt_id")
        )
        if "timestamp" in metadata:
            episode.start_timestamp = to_ns(metadata["timestamp"])
        episode.task_index = payload.get("task_index", metadata.get("task_index", 0))
        episode.metadata = payload.get("episode", {})
        if not isinstance(episode.metadata, dict):
            raise ValueError("episode metadata must be an object")
        # The episode is the open one only once its directory exists.
        self.writer = self._dataset_writer.create_episode_writer(episode)
        self.episode = episode

    def _finish(self, payload):
        if self.episode.error is not None:
            raise ValueError(_unsaved(self.episode))
        episode_metadata = payload.get("episode", {})
        if not isinstance(episode_metadata, dict):
            raise ValueError("episode metadata must be an object")
        try:
            self._dataset_writer.finish_episode(
                self.episode, episode_metadata, writer=self.writer
            )
        except BadMessage as error:
            # Found only now, when the last rows were staged.
            self.refuse(error)
            raise ValueError(_unsaved(self.episode)) from error
        self.episode = self.writer = None


def _record_events(event_reader, dataset_writer, node):
    """Record events read by event_reader until they end or quit is received.

    ``node`` sends the command results.
    """
    recording = Recording(dataset_writer)
    # Camera frames and arm observations take their time from the rule shared
    # with the observer (see source_time.py).
    source_time = SourceTime()

    for event in event_reader:
        if event["type"] != "INPUT":
            continue

        event_id = event["id"]
        metadata = event["metadata"]
        if event_id == "command":
            command = event["value"][0].as_py()
            episode = recording.episode
            try:
                recording.run(command, metadata)
            except Exception as error:
                print(f"Ignoring {command!r} command: {error}", flush=True)
                number = episode.number if episode is not None else None
                _send_command_result(node, command, False, number, error)
            else:
                # The episode the command was about: the one it ended or opened.
                episode = episode or recording.episode
                number = episode.number if episode is not None else None
                _send_command_result(node, command, True, number)
            if recording.quitting:
                break
            continue

        if event_id == "ker_metadata":
            # KER leader device metadata (JSON) from the KER node.
            ker_metadata = json.loads(event["value"][0].as_py())
            dataset_writer.set_leader_ker_metadata(ker_metadata)
            continue

        # Evaluated for every message, also while not recording: the first
        # sample of the arms and of each camera selects its timestamp field
        # for the process lifetime.
        sample_time = sample_error = None
        try:
            sample_time = _sample_time(event, source_time)
        except ValueError as error:
            sample_error = error

        episode = recording.episode
        if not _in_episode(episode, metadata, sample_time) or episode.error is not None:
            continue
        try:
            if sample_error is not None:
                raise sample_error
            _record(event, sample_time, recording.writer)
        except Exception as error:
            # The episode is not saved, and the recorder goes on: the next
            # episode may be fine, and the sender of the commands is told.
            recording.refuse(f"{event_id}: {error}")
            print(
                f"Episode {episode.number} stops recording: {episode.error}", flush=True
            )
            _send_command_result(node, "record", False, episode.number, episode.error)


def _unsaved(episode):
    return (
        f"episode {episode.number} cannot be saved, cancel it: a message could "
        f"not be recorded: {episode.error}"
    )


def _record(event, sample_time, writer):
    """Write one data message, observed at ``sample_time``, into the open episode."""
    event_id, metadata = event["id"], event["metadata"]

    if event_id.startswith("table_"):
        name = event_id.removeprefix("table_")
        writer.write_row(
            pathlib.Path("tables") / f"{name}.parquet",
            event_id,
            event["value"],
            metadata,
        )
        return

    if event_id.startswith("camera_"):
        writer.write_camera_image(
            event_id.removeprefix("camera_"),
            event["value"],
            sample_time,
            metadata["encoding"],
        )
        return

    output = state_output(event_id)
    if output is None:
        return
    path, bare = output
    # An action is timed by the dispatch of its command, which may be before
    # the episode: the command the arm still holds when the episode starts.
    if event_id.endswith("_action") and "dispatch_timestamp" in metadata:
        timestamp = to_ns(metadata["dispatch_timestamp"])
    else:
        timestamp = sample_time
    if timestamp is None:
        raise ValueError("the message has no timestamp")
    value = event["value"]
    if (
        event_id.startswith("arm_")
        and isinstance(value, pa.StructArray)
        and "new_position" in value.type.names
    ):
        value = value.field("new_position")
    writer.write_row(
        path,
        event_id,
        value,
        metadata,
        timestamp=timestamp,
        bare=bare,
        float32=True,
        only=STATE_FIELDS,
    )


if __name__ == "__main__":
    main()
