"""Simulation-GT task graph grounded to observation-only scene nodes."""

from __future__ import annotations

import re


_ALIASES = (
    {"mug", "cup"},
    {"machine", "grinder"},
    {"cabinet", "cupboard"},
    {"button", "switch", "control"},
    {"robot", "arm", "gripper"},
)
_IGNORE = {
    "a", "an", "and", "from", "in", "on", "the", "to", "under",
    "pick", "place", "press", "put", "up",
}


def _words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", text.lower())) - _IGNORE
    output = set(words)
    for group in _ALIASES:
        if words & group:
            output.update(group)
    return output


def _semantic_score(left: str, right: str) -> float:
    left_words, right_words = _words(left), _words(right)
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words)


def _camel_words(value: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", value).lower()


def _entity_label(teacher: dict, entity_id: str) -> str:
    if entity_id == "robot":
        return "robot arm gripper"
    if entity_id in teacher["scene"]["objects"]:
        return teacher["scene"]["objects"][entity_id]["cat"]
    if entity_id in teacher["scene"]["fixtures"]:
        return _camel_words(teacher["scene"]["fixtures"][entity_id]["cls"])
    return entity_id.replace("_", " ")


def build_gt_task_graph(teacher: dict, frame: int, scene_graph: dict) -> dict:
    """Create GT task topology/status and ground arguments to observed entities.

    Simulator IDs are retained only as supervision provenance on cross edges;
    they never become deployment scene nodes. When an entity hierarchy is
    supplied, grounding targets persistent entities/parts instead of bbox leaves.
    """
    source = teacher["task_graph"]
    nodes = [
        {
            "id": f"gt/activity/{source['activity']}",
            "kind": "activity",
            "label": source["activity"],
            "status": "active",
            "source": "simulation_gt",
        },
        {
            "id": f"gt/task/{source['composite']}",
            "kind": "composite",
            "label": source["composite"],
            "status": "active",
            "source": "simulation_gt",
        },
    ]
    edges = [{
        "type": "decomposes_to",
        "source": nodes[0]["id"],
        "target": nodes[1]["id"],
    }]
    entity_nodes = [
        node for node in scene_graph["nodes"] if node["kind"] in {"entity", "part"}
    ]
    observations = entity_nodes or [
        node for node in scene_graph["nodes"] if node["kind"] == "observation"
    ]
    atomic_ids: dict[str, str] = {}
    grounding = []
    previous_step = None

    atomic_spans: dict[str, tuple[int, int]] = {}
    for item in source["subtasks"]:
        start, end = atomic_spans.get(item["atomic"], (item["start"], item["end"]))
        atomic_spans[item["atomic"]] = (min(start, item["start"]), max(end, item["end"]))

    for item in source["subtasks"]:
        atomic_id = atomic_ids.get(item["atomic"])
        if atomic_id is None:
            atomic_id = f"gt/atomic/{item['atomic']}"
            atomic_ids[item["atomic"]] = atomic_id
            start, end = atomic_spans[item["atomic"]]
            status = "completed" if frame > end else "active" if frame >= start else "pending"
            nodes.append({
                "id": atomic_id, "kind": "subtask", "label": item["atomic"],
                "status": status, "source": "simulation_gt",
            })
            edges.append({
                "type": "decomposes_to",
                "source": f"gt/task/{source['composite']}",
                "target": atomic_id,
            })

        status = (
            "completed" if frame > item["end"]
            else "active" if frame >= item["start"]
            else "pending"
        )
        step_id = f"gt/step/{item['idx']:02d}:{item['stage']}"
        nodes.append({
            "id": step_id,
            "kind": "step",
            "label": item["instruction"],
            "stage": item["stage"],
            "status": status,
            "frame_span": [item["start"], item["end"]],
            "preconditions": item["pre"],
            "postconditions": item["post"],
            "source": "simulation_gt",
        })
        edges.append({"type": "decomposes_to", "source": atomic_id, "target": step_id})
        if previous_step is not None:
            edges.append({"type": "precedes", "source": previous_step, "target": step_id})
        previous_step = step_id

        candidates: dict[str, tuple[float, str, str]] = {}
        for argument in item.get("args", []):
            target_label = _entity_label(teacher, argument)
            for observation in observations:
                score = _semantic_score(target_label, observation["label"])
                if score >= 0.5:
                    current = candidates.get(observation["id"])
                    value = (score, argument, target_label)
                    if current is None or score > current[0]:
                        candidates[observation["id"]] = value
        # Instruction grounding includes visually named parts absent from the
        # simulator argument list (for example dispenser and start button).
        for observation in observations:
            score = _semantic_score(observation["label"], item["instruction"])
            if score >= 0.75 and observation["id"] not in candidates:
                candidates[observation["id"]] = (
                    score, "instruction_phrase", observation["label"]
                )
        for target, (score, gt_id, gt_label) in candidates.items():
            grounding.append({
                "type": "gt_grounded_to_observation",
                "source": step_id,
                "target": target,
                "confidence": score,
                "gt_entity_id": gt_id,
                "gt_semantic_label": gt_label,
                "active": status == "active",
            })

    return {
        "nodes": nodes,
        "edges": edges,
        "grounding_edges": grounding,
        "source": {
            "type": "simulation_gt",
            "episode": teacher["episode"],
            "frame": frame,
            "privileged_use": "training_supervision_and_visualization_only",
        },
    }
