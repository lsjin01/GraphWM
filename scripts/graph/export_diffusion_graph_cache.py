#!/usr/bin/env python3
"""Convert hierarchical scene-task graph GT to Diffusion Policy graph tensors."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


TYPE_INDEX = {
    "scene": 0, "agent": 1, "object": 2, "fixture": 3, "part": 4,
}
REL_INDEX = {
    "contains": 0, "has_part": 1, "temporally_contains": 2,
    "holding": 3, "holds": 3,
    "near": 4,
    "under": 5, "aligned_under": 5,
    "interacts_with": 6,
}


def read_json(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def encode_episode(
    doc: dict, node_dim: int = 32, future_offset: int = 16
) -> dict[str, np.ndarray]:
    graph_nodes = doc["scene_graph"]["nodes"]
    node_ids = [node["id"] for node in graph_nodes]
    index = {node_id: idx for idx, node_id in enumerate(node_ids)}
    frames = doc["frames"]
    count, n_nodes = len(frames), len(graph_nodes)
    nodes = np.zeros((count, n_nodes, node_dim), dtype=np.float32)
    adj = np.zeros((count, n_nodes, n_nodes), dtype=np.float32)
    active_task = np.full(count, -1, dtype=np.int16)
    primitive_ids = [
        node["id"] for node in doc["task_graph"]["nodes"]
        if node["kind"] == "primitive"
    ]
    primitive_index = {node_id: idx for idx, node_id in enumerate(primitive_ids)}
    grounding = {}
    for task_id, scene_id, _ in doc["task_scene_grounding"]:
        grounding.setdefault(task_id, set()).add(scene_id)

    for idx, meta in enumerate(graph_nodes):
        nodes[:, idx, TYPE_INDEX[meta["kind"]]] = 1
        nodes[:, idx, 5] = float(meta["level"]) / 4.0
        nodes[:, idx, 6] = float(idx) / max(n_nodes - 1, 1)
    diag = np.arange(n_nodes)
    adj[:, diag, diag] = 1

    static_edges = doc["scene_graph"]["static_edges"]
    for src, dst, relation in static_edges:
        if src in index and dst in index:
            i, j = index[src], index[dst]
            adj[:, i, j] = adj[:, j, i] = 1
            rel = REL_INDEX.get(relation)
            if rel is not None:
                nodes[:, j, 16 + rel] = 1

    previous_positions: dict[str, np.ndarray] = {}
    for t, frame in enumerate(frames):
        task_id = frame.get("active_task")
        active_task[t] = primitive_index.get(task_id, -1)
        for scene_id in grounding.get(task_id, ()):
            if scene_id in index:
                nodes[t, index[scene_id], 7] = 1  # grounded to active subtask
        for scene_id, state in frame.get("node_state", {}).items():
            if scene_id not in index or "position" not in state:
                continue
            pos = np.asarray(state["position"], dtype=np.float32)
            nodes[t, index[scene_id], 8:11] = pos
            quaternion = state.get("quaternion_wxyz")
            if quaternion is not None:
                nodes[t, index[scene_id], 12:16] = np.asarray(
                    quaternion, dtype=np.float32
                )
            old = previous_positions.get(scene_id)
            if old is not None:
                nodes[t, index[scene_id], 11] = np.linalg.norm(pos - old)
            previous_positions[scene_id] = pos
        for src, dst, relation in frame.get("dynamic_edges", []):
            if src not in index or dst not in index:
                continue
            i, j = index[src], index[dst]
            adj[t, i, j] = adj[t, j, i] = 1
            rel = REL_INDEX.get(relation)
            if rel is not None:
                nodes[t, j, 16 + rel] = 1
        predicates = frame.get("predicates", {})
        nodes[t, :, 24] = float(predicates.get("success", False))
        nodes[t, :, 25] = float(predicates.get("mug_under_dispenser", False))
        nodes[t, :, 26] = float(predicates.get("machine_on", False))
        nodes[t, :, 27] = float(predicates.get("gripper_button_far", False))

    future_offset = max(int(future_offset), 1)
    future_index = np.minimum(
        np.arange(count, dtype=np.int64) + future_offset, count - 1)
    future_nodes = nodes[future_index]
    future_adj = adj[future_index]
    valid = np.ones(count, dtype=np.float32)
    valid[max(count - future_offset, 0):] = 0
    return {
        "scene_nodes": nodes,
        "scene_adj": adj,
        "future_scene_nodes": future_nodes,
        "future_scene_adj": future_adj,
        "future_scene_valid": valid,
        "active_task": active_task,
        "node_ids": np.asarray(node_ids),
        "primitive_task_ids": np.asarray(primitive_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--node-dim", type=int, default=32)
    parser.add_argument("--future-offset", type=int, default=16)
    args = parser.parse_args()
    paths = sorted(args.input_root.glob("episode_*.graph_gt.json*"))
    if args.limit:
        paths = paths[:args.limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary = {"episodes": 0, "frames": 0, "node_dim": args.node_dim,
               "future_offset": args.future_offset,
               "format": "hierarchical_scene_task_v4"}
    for path in paths:
        doc = read_json(path)
        arrays = encode_episode(doc, args.node_dim, args.future_offset)
        episode = int(doc["episode"])
        np.savez_compressed(
            args.output_root / f"episode_{episode:06d}.npz", **arrays)
        summary["episodes"] += 1
        summary["frames"] += len(doc["frames"])
    with open(args.output_root / "cache_manifest.json", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
