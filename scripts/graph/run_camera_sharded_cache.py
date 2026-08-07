"""Validation helpers for camera-sharded graph-cache generation."""

from __future__ import annotations

from pathlib import Path


def parse_shards(values: list[str]) -> dict[str, Path]:
    shards: dict[str, Path] = {}
    for value in values:
        camera, separator, path = value.partition("=")
        if not separator or not camera or not path:
            raise ValueError(f"invalid shard specification: {value!r}")
        if camera in shards:
            raise ValueError(f"duplicate camera shard: {camera}")
        shards[camera] = Path(path)
    return shards


def validate_shard(
    payload: dict,
    *,
    camera: str,
    episode: int,
    instruction: str,
    frame_start: int,
    frame_end: int,
    detector: str,
    consensus_detector: str,
    tracker: str,
    semantic_verifier: str,
) -> None:
    expected = {
        "episode": episode,
        "instruction": instruction,
        "cameras": [camera],
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"{key} mismatch: {payload.get(key)!r} != {value!r}")
    provenance = payload.get("provenance", {})
    checks = {
        "source_frame_range": [frame_start, frame_end],
        "detector": detector,
        "consensus_detector": consensus_detector,
        "tracker": tracker,
        "semantic_verifier": semantic_verifier,
    }
    for key, value in checks.items():
        if provenance.get(key) != value:
            raise ValueError(f"{key} mismatch: {provenance.get(key)!r} != {value!r}")
