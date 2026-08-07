import pytest

from graph_world_model.perception.cache_merge import merge_camera_caches


def shard(camera, node_id, *, source_start=10, control=1):
    return {
        "format": "graph_world_model.grounded_sam2_episode.v1",
        "episode": 3,
        "instruction": "move cup",
        "frame_count": 2,
        "fps": 20.0,
        "cameras": [camera],
        "vocabulary": ["cup"],
        "query_mode": "descriptive",
        "detection_queries": ["cup"],
        "graph": {
            "persistent_nodes": [{
                "id": node_id,
                "label": "cup",
                "camera": camera,
                "detector_score": .8,
            }],
            "frames": [{
                "frame": index,
                "source_frame": source_start + index,
                "time_sec": (source_start + index) / 20,
                "node_states": [{
                    "id": node_id,
                    "visible": True,
                    "bbox": [.1, .1, .2, .2],
                    "confidence": .9,
                }],
                "edges": [],
                "edge_delta": {"added": [], "removed": []},
                "control_state": {"value": control},
            } for index in range(2)],
        },
        "provenance": {
            "detector": "tiny",
            "consensus_detector": "tiny",
            "tracker": "sam2",
            "semantic_verifier": "clip",
            "perception_bootstrap": "instruction_only",
            "source_frame_range": [source_start, source_start + 2],
            "validation_frames": {camera: [0, 1]},
            "anchor_detections": {camera: []},
            "rejected_anchor_detections": {camera: []},
        },
    }


def test_merge_camera_caches_preserves_aligned_states():
    merged = merge_camera_caches([
        shard("left", "left/cup"),
        shard("right", "right/cup"),
    ])
    assert merged["cameras"] == ["left", "right"]
    assert len(merged["graph"]["persistent_nodes"]) == 2
    assert len(merged["graph"]["frames"][0]["node_states"]) == 2
    assert merged["provenance"]["camera_shards_merged"]
    assert set(merged["provenance"]["validation_frames"]) == {"left", "right"}


def test_merge_camera_caches_rejects_temporal_mismatch():
    with pytest.raises(ValueError, match="source ranges differ"):
        merge_camera_caches([
            shard("left", "left/cup"),
            shard("right", "right/cup", source_start=11),
        ])


def test_merge_camera_caches_rejects_overlapping_camera():
    with pytest.raises(ValueError, match="overlap"):
        merge_camera_caches([
            shard("left", "left/cup"),
            shard("left", "left/cup-2"),
        ])


def test_merge_camera_caches_rejects_different_models():
    first = shard("left", "left/cup")
    second = shard("right", "right/cup")
    second["provenance"]["detector"] = "base"
    with pytest.raises(ValueError, match="model mismatch for detector"):
        merge_camera_caches([first, second])
