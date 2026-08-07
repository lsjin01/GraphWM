"""Build the compact task-conditioned graph consumed by a world model."""

from __future__ import annotations

from copy import deepcopy


def annotate_runtime_status(
    task_graph: dict,
    *,
    completed_phase: str = "task/phase/acquire_mug",
    active_phase: str = "task/phase/position_mug",
) -> dict:
    """Attach execution status without making recovery branches active."""
    graph = deepcopy(task_graph)
    parents = {}
    children = {}
    by_id = {node["id"]: node for node in graph["nodes"]}
    for edge in graph["edges"]:
        if edge["type"] != "decomposes_to":
            continue
        parents[edge["target"]] = edge["source"]
        children.setdefault(edge["source"], []).append(edge["target"])

    def descendants(node_id: str) -> set[str]:
        result = set()
        stack = list(children.get(node_id, []))
        while stack:
            child = stack.pop()
            result.add(child)
            stack.extend(children.get(child, []))
        return result

    completed = {completed_phase, *descendants(completed_phase)}
    active_family = {active_phase, *descendants(active_phase)}
    ancestors = set()
    current = active_phase
    while current in parents:
        current = parents[current]
        ancestors.add(current)

    for node in graph["nodes"]:
        node_id, kind = node["id"], node["kind"]
        if kind == "recovery":
            node["status"] = "standby"
        elif node_id in completed:
            node["status"] = "completed"
        elif node_id == active_phase or node_id in ancestors:
            node["status"] = "active"
        elif node_id in active_family:
            node["status"] = "ready"
        else:
            node["status"] = "pending"
    return graph


def build_sparse_runtime_graph(scene_graph: dict, task_graph: dict) -> dict:
    """Remove observation evidence and retain the active task branch and its scene support."""
    task = annotate_runtime_status(task_graph)
    by_task_id = {node["id"]: node for node in task["nodes"]}
    keep_task = {
        node["id"] for node in task["nodes"]
        if node["status"] in {"active", "ready"} and node["kind"] != "recovery"
    }
    # Preserve only hierarchy edges within the working branch. Temporal/recovery
    # edges remain available in the full provenance graph.
    task_edges = [
        edge for edge in task["edges"]
        if edge["type"] == "decomposes_to"
        and edge["source"] in keep_task and edge["target"] in keep_task
    ]
    working_task = {
        **{key: value for key, value in task.items() if key not in {"nodes", "edges"}},
        "nodes": [node for node in task["nodes"] if node["id"] in keep_task],
        "edges": task_edges,
        "runtime_policy": "active branch; recovery loaded only on failure",
    }

    grounded = {
        target
        for node in working_task["nodes"]
        for target in node.get("grounding_ids", [])
    }
    by_scene_id = {node["id"]: node for node in scene_graph["nodes"]}
    # Robot state is always required for action-conditioned prediction.
    for node in scene_graph["nodes"]:
        if node.get("kind") in {"entity", "part"} and node.get("label") in {
            "robot", "gripper"
        }:
            grounded.add(node["id"])
    parents = {
        edge["target"]: edge["source"]
        for edge in scene_graph["edges"]
        if edge["type"] in {"contains_entity", "has_part", "has_state"}
    }
    keep_scene = {"scene/kitchen"}
    for node_id in grounded:
        while node_id in by_scene_id and node_id not in keep_scene:
            keep_scene.add(node_id)
            node_id = parents.get(node_id, "")
    scene_edges = [
        edge for edge in scene_graph["edges"]
        if edge["source"] in keep_scene and edge["target"] in keep_scene
        and edge["type"] != "evidence_from"
    ]
    working_scene = {
        "nodes": [node for node in scene_graph["nodes"] if node["id"] in keep_scene],
        "edges": scene_edges,
        "runtime_policy": "persistent task-relevant entities; observations stored as provenance",
    }
    return {
        "scene_graph": working_scene,
        "task_graph": working_task,
        "provenance": {
            "full_scene_node_count": len(scene_graph["nodes"]),
            "full_task_node_count": len(task_graph["nodes"]),
            "observation_evidence": [
                node for node in scene_graph["nodes"] if node.get("kind") == "observation"
            ],
        },
    }
