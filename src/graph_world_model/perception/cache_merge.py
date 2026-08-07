"""Merge independently generated camera shards into one episode cache."""

from __future__ import annotations

from copy import deepcopy

from .track_dynamics import add_track_dynamics


def _require_equal(shards: list[dict], key: str) -> object:
    values = [shard.get(key) for shard in shards]
    if any(value != values[0] for value in values[1:]):
        raise ValueError(f"camera cache mismatch for {key}: {values}")
    return values[0]


def merge_camera_caches(shards: list[dict]) -> dict:
    """Merge disjoint camera caches with strict temporal alignment checks."""
    if not shards:
        raise ValueError("at least one camera cache is required")
    for shard in shards:
        if shard.get("format") != "graph_world_model.grounded_sam2_episode.v1":
            raise ValueError(f"unsupported cache format: {shard.get('format')}")

    for key in ("episode", "instruction", "frame_count", "fps"):
        _require_equal(shards, key)
    for key in ("query_mode", "vocabulary", "detection_queries"):
        _require_equal(shards, key)
    for key in (
        "detector",
        "consensus_detector",
        "tracker",
        "semantic_verifier",
        "perception_bootstrap",
    ):
        values = [shard.get("provenance", {}).get(key) for shard in shards]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"camera cache model mismatch for {key}: {values}")
    source_ranges = [
        shard.get("provenance", {}).get("source_frame_range")
        for shard in shards
    ]
    if any(value != source_ranges[0] for value in source_ranges[1:]):
        raise ValueError(f"camera cache source ranges differ: {source_ranges}")

    cameras = [camera for shard in shards for camera in shard["cameras"]]
    if len(cameras) != len(set(cameras)):
        raise ValueError(f"camera caches overlap: {cameras}")
    nodes = [
        deepcopy(node)
        for shard in shards
        for node in shard["graph"]["persistent_nodes"]
    ]
    node_ids = [node["id"] for node in nodes]
    if len(node_ids) != len(set(node_ids)):
        raise ValueError("persistent node IDs overlap across camera caches")

    frame_count = int(shards[0]["frame_count"])
    merged_frames = []
    previous_edges: set[tuple[str, str, str]] = set()
    for index in range(frame_count):
        frames = [shard["graph"]["frames"][index] for shard in shards]
        signatures = [
            (
                frame.get("frame"),
                frame.get("source_frame"),
                frame.get("time_sec"),
                frame.get("control_state"),
            )
            for frame in frames
        ]
        if any(signature != signatures[0] for signature in signatures[1:]):
            raise ValueError(
                f"camera cache temporal/control mismatch at frame {index}"
            )
        edge_set = {
            tuple(edge)
            for frame in frames
            for edge in frame.get("edges", [])
        }
        merged_frames.append({
            "frame": frames[0]["frame"],
            **({
                "source_frame": frames[0]["source_frame"]
            } if "source_frame" in frames[0] else {}),
            "time_sec": frames[0]["time_sec"],
            "node_states": [
                deepcopy(state)
                for frame in frames
                for state in frame["node_states"]
            ],
            "edges": [list(edge) for edge in sorted(edge_set)],
            "edge_delta": {
                "added": [
                    list(edge) for edge in sorted(edge_set - previous_edges)
                ],
                "removed": [
                    list(edge) for edge in sorted(previous_edges - edge_set)
                ],
            },
            "control_state": deepcopy(frames[0].get("control_state", {})),
        })
        previous_edges = edge_set

    first = shards[0]
    provenance = deepcopy(first.get("provenance", {}))
    provenance.update({
        "camera_shards_merged": True,
        "camera_shards": [{
            "cameras": shard["cameras"],
            "node_count": len(shard["graph"]["persistent_nodes"]),
            "validation_frames": shard.get("provenance", {}).get(
                "validation_frames", {}
            ),
        } for shard in shards],
        "validation_frames": {
            camera: frames
            for shard in shards
            for camera, frames in shard.get("provenance", {}).get(
                "validation_frames", {}
            ).items()
        },
        "anchor_detections": {
            camera: detections
            for shard in shards
            for camera, detections in shard.get("provenance", {}).get(
                "anchor_detections", {}
            ).items()
        },
        "rejected_anchor_detections": {
            camera: detections
            for shard in shards
            for camera, detections in shard.get("provenance", {}).get(
                "rejected_anchor_detections", {}
            ).items()
        },
    })
    output = {
        "format": first["format"],
        "episode": first["episode"],
        "instruction": first["instruction"],
        "frame_count": first["frame_count"],
        "fps": first["fps"],
        "cameras": cameras,
        "vocabulary": sorted({
            label for shard in shards for label in shard.get("vocabulary", [])
        }),
        "query_mode": first.get("query_mode"),
        "detection_queries": list(dict.fromkeys(
            query
            for shard in shards
            for query in shard.get("detection_queries", [])
        )),
        "graph": {
            "persistent_nodes": nodes,
            "frames": merged_frames,
        },
        "provenance": provenance,
    }
    return add_track_dynamics(output)
