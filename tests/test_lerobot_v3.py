import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from graph_world_model.data.lerobot_v3 import (
    locate_episode_segment,
    locate_video_segment,
    read_episode_control,
)


def make_dataset(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "data" / "chunk-000").mkdir(parents=True)
    (tmp_path / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"fps": 20}))
    pq.write_table(pa.table({
        "episode_index": [0, 0, 1, 1, 1],
        "frame_index": [0, 1, 0, 1, 2],
        "timestamp": [0.0, .05, 0.0, .05, .1],
        "action": [[0.0, -1.0], [0.1, -1.0], [0.2, 1.0], [0.3, 1.0], [0.4, 0.0]],
        "observation.state": [[0.0], [0.1], [0.2], [0.3], [0.4]],
    }), tmp_path / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.table({
        "episode_index": [0, 1],
        "length": [2, 3],
        "videos/observation.images.eye/chunk_index": [0, 2],
        "videos/observation.images.eye/file_index": [4, 7],
        "videos/observation.images.eye/from_timestamp": [1.0, 2.5],
        "videos/observation.images.eye/to_timestamp": [1.1, 2.65],
    }), tmp_path / "meta" / "episodes" / "chunk-000" / "file-000.parquet")


def test_locates_episode_inside_lerobot_video_shard(tmp_path):
    make_dataset(tmp_path)
    result = locate_episode_segment(tmp_path, 1)
    assert result["chunk"] == "chunk-000"
    assert result["file"] == "file-000"
    assert result["start_frame"] == 2
    assert result["frame_count"] == 3
    assert result["fps"] == 20


def test_missing_episode_raises(tmp_path):
    make_dataset(tmp_path)
    with pytest.raises(KeyError):
        locate_episode_segment(tmp_path, 2)


def test_reads_control_from_exact_episode_rows(tmp_path):
    make_dataset(tmp_path)
    actions, proprio = read_episode_control(tmp_path, 1)
    assert actions.shape == (3, 2)
    assert proprio.shape == (3, 1)
    assert actions[:, -1].tolist() == [1.0, 1.0, 0.0]


def test_video_segment_uses_modality_specific_episode_metadata(tmp_path):
    make_dataset(tmp_path)
    result = locate_video_segment(tmp_path, "eye", 1)
    assert result["video_path"].name == "file-007.mp4"
    assert result["video_path"].parent.name == "chunk-002"
    assert result["start_frame"] == 50
    assert result["frame_count"] == 3
