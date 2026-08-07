"""Temporal accumulation of per-frame open-vocabulary scene graphs."""

from __future__ import annotations

from copy import deepcopy

from graph_world_model.perception.observation_hierarchy import (
    build_observation_hierarchy,
)


def build_episode_observation_graph(frame_graphs: list[dict]) -> dict:
    """Accumulate detector outputs before persistent-entity association.

    Each observation keeps its frame and camera provenance. Persistent entity
    nodes are associated over the accumulated evidence, while observations are
    never discarded merely because they are irrelevant to the current action.
    """
    if not frame_graphs:
        raise ValueError("at least one frame graph is required")
    observations = []
    frames = []
    for graph in sorted(frame_graphs, key=lambda item: item["frame"]):
        frame = int(graph["frame"])
        frames.append(frame)
        for node in graph["scene_graph"]["nodes"]:
            if node.get("kind") != "observation":
                continue
            value = deepcopy(node)
            old_id = value["id"]
            value["id"] = f"frame/{frame:06d}/{old_id}"
            value["observation"]["frame"] = frame
            observations.append(value)
    hierarchy = build_observation_hierarchy({"nodes": observations, "edges": []})
    hierarchy["temporal_scope"] = {
        "episode": frame_graphs[0].get("episode"),
        "frames": sorted(set(frames)),
        "frame_count": len(set(frames)),
        "policy": "union of observations; entity association across time",
    }
    return hierarchy
