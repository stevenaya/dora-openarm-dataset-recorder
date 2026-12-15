"""Regression checks for long episodes and Dora buffer ownership."""

import gc
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dora_openarm_dataset_recorder.main import DatasetWriter, Episode
from dora_openarm_dataset_recorder.state_spool import StateSpool


def make_writer(tmp_path):
    dataset = DatasetWriter(tmp_path / "dataset", {})
    episode = Episode(number=0)
    return dataset, episode, dataset.create_episode_writer(episode)


def test_pending_row_does_not_retain_input_buffer(tmp_path):
    dataset, episode, writer = make_writer(tmp_path)
    backing = np.arange(100_000, dtype=np.float32)
    owner = weakref.ref(backing)
    # A tiny Arrow slice can keep a much larger underlying allocation alive.
    value = pa.array(backing).slice(0, 8)
    writer.write_state("arm_right_observation", value, 123, {})
    del value, backing
    gc.collect()
    assert owner() is None
    dataset.finish_episode(episode, writer=writer)
    table = pq.read_table(tmp_path / "dataset/episodes/0/obs/arms/right/state.parquet")
    assert table["qpos"].to_pylist() == [list(range(8))]


def test_multibatch_episode_preserves_values_order_and_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(StateSpool, "BATCH_ROWS", 7)
    dataset, episode, writer = make_writer(tmp_path)
    timestamps = [1_700_000_000_123_456_789 + i for i in range(100)]
    for i, timestamp in enumerate(timestamps):
        value = pa.array([{"qpos": [float(i)], "qvel": [0.5], "tmos": [30]}])
        for side in ("left", "right"):
            for kind in ("action", "observation"):
                writer.write_state(
                    f"arm_{side}_{kind}",
                    value,
                    timestamp,
                    {"chunk_id": str(i), "blended_chunk_id": None},
                )
        writer.write_state("elevation_action", pa.array([float(i)]), timestamp, {})
        assert all(len(spool.rows) < 7 for spool in writer._state_spools.values())
    assert not episode.right_actions
    dataset.finish_episode(episode, writer=writer)
    base = tmp_path / "dataset/episodes/0"
    assert not (base / ".state-spool").exists()
    for side in ("left", "right"):
        for kind in ("action", "obs"):
            table = pq.read_table(base / kind / "arms" / side / "state.parquet")
            assert table["timestamp"].cast(pa.int64()).to_pylist() == timestamps
            assert table["qpos"].to_pylist() == [[float(i)] for i in range(100)]
            assert table["qvel"].to_pylist() == [[0.5]] * 100
            assert "tmos" not in table.column_names
            if kind == "action":
                assert table["chunk_id"].to_pylist() == [str(i) for i in range(100)]
                assert table["blended_chunk_id"].to_pylist() == [None] * 100
    table = pq.read_table(base / "action/lifter/elevation.parquet")
    assert table["value"].to_pylist() == [[float(i)] for i in range(100)]


def test_commit_failure_can_retry_after_more_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(StateSpool, "BATCH_ROWS", 2)
    dataset, episode, writer = make_writer(tmp_path)
    for i in range(3):
        writer.write_state("arm_left_action", pa.array([float(i)]), i, {})
    original = dataset._write_metadata_file

    def fail():
        raise OSError("metadata disk failure")

    monkeypatch.setattr(dataset, "_write_metadata_file", fail)
    with pytest.raises(OSError, match="metadata disk failure"):
        dataset.finish_episode(episode, writer=writer)
    assert not (tmp_path / "dataset/episodes/0").exists()
    writer.write_state("arm_left_action", pa.array([3.0]), 3, {})
    monkeypatch.setattr(dataset, "_write_metadata_file", original)
    dataset.finish_episode(episode, writer=writer)
    table = pq.read_table(
        tmp_path / "dataset/episodes/0/action/arms/left/state.parquet"
    )
    assert table["qpos"].to_pylist() == [[float(i)] for i in range(4)]


def test_cancel_removes_flushed_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(StateSpool, "BATCH_ROWS", 1)
    _, _, writer = make_writer(tmp_path)
    writer.write_state("elevation_observation", pa.array([1.0]), 1, {})
    assert list((tmp_path / "dataset/episodes/.partial-0").rglob("*.parquet"))
    writer.cancel()
    assert not list((tmp_path / "dataset/episodes").iterdir())


def test_wrapped_new_position_keeps_existing_format(tmp_path):
    dataset, episode, writer = make_writer(tmp_path)
    writer.write_state(
        "arm_right_action", pa.array([{"new_position": {"qpos": [0.5]}}]), 9, {}
    )
    dataset.finish_episode(episode, writer=writer)
    table = pq.read_table(
        tmp_path / "dataset/episodes/0/action/arms/right/state.parquet"
    )
    assert table["qpos"].to_pylist() == [[0.5]]
