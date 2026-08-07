import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "graph" / "run_camera_sharded_cache.py"
SPEC = importlib.util.spec_from_file_location("camera_sharded_runner", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_parse_shards_rejects_duplicate_camera():
    with pytest.raises(ValueError, match="duplicate"):
        MODULE.parse_shards([
            "robot0_eye_in_hand=a.json",
            "robot0_eye_in_hand=b.json",
        ])


def test_validate_shard_checks_model_and_source_range():
    payload = {
        "episode": 1,
        "instruction": "move cup",
        "cameras": ["robot0_eye_in_hand"],
        "provenance": {
            "source_frame_range": [10, 20],
            "detector": "d",
            "consensus_detector": "c",
            "tracker": "s",
            "semantic_verifier": "v",
        },
    }
    MODULE.validate_shard(
        payload,
        camera="robot0_eye_in_hand",
        episode=1,
        instruction="move cup",
        frame_start=10,
        frame_end=20,
        detector="d",
        consensus_detector="c",
        tracker="s",
        semantic_verifier="v",
    )
    with pytest.raises(ValueError, match="detector"):
        MODULE.validate_shard(
            payload,
            camera="robot0_eye_in_hand",
            episode=1,
            instruction="move cup",
            frame_start=10,
            frame_end=20,
            detector="different",
            consensus_detector="c",
            tracker="s",
            semantic_verifier="v",
        )
