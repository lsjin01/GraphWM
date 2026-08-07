"""Build a compact hierarchical task graph from a successful simulator episode."""

from __future__ import annotations

from collections import defaultdict


CONCEPT_ALIASES = {
    "mug": ("mug", "cup"),
    "coffee_machine": ("coffee_machine",),
    "button": ("button",),
    "dispenser": ("dispenser",),
}


def build_compact_gt_task_episode(payload: dict, annotation: dict) -> dict:
    """Replace an LLM-expanded plan with the annotated simulator execution path."""
    steps = annotation["compact_gt_task_path"]
    instruction = "task/instruction"
    activity = "task/activity/brewing"
    composite = "task/composite/prepare_coffee"
    nodes = [
        {"id": instruction, "kind": "instruction", "label": payload["instruction"]},
        {"id": activity, "kind": "activity", "label": "brewing"},
        {"id": composite, "kind": "composite", "label": "prepare coffee"},
    ]
    edges = [
        {"type": "decomposes_to", "source": instruction, "target": activity},
        {"type": "decomposes_to", "source": activity, "target": composite},
    ]
    atomics: dict[str, str] = {}
    phases: dict[tuple[str, str], str] = {}
    for step in steps:
        atomic_id = f"task/atomic/{step['atomic']}"
        if step["atomic"] not in atomics:
            atomics[step["atomic"]] = atomic_id
            nodes.append({
                "id": atomic_id, "kind": "atomic",
                "label": step["atomic"].replace("_", " "),
            })
            edges.append({
                "type": "decomposes_to", "source": composite, "target": atomic_id,
            })
        phase_key = (step["atomic"], step["phase"])
        phase_id = f"task/phase/{step['phase']}"
        if phase_key not in phases:
            phases[phase_key] = phase_id
            nodes.append({
                "id": phase_id, "kind": "phase",
                "label": step["phase"].replace("_", " "),
            })
            edges.append({
                "type": "decomposes_to", "source": atomic_id, "target": phase_id,
            })
        nodes.append({
            "id": step["id"], "kind": "primitive", "label": step["label"],
            "frame_span": [step["start"], step["end"]],
            "concepts": step["concepts"], "source": "simulator_gt_execution_path",
        })
        edges.append({
            "type": "decomposes_to", "source": phase_id, "target": step["id"],
        })
    for before, after in zip(steps, steps[1:]):
        edges.append({
            "type": "precedes", "source": before["id"], "target": after["id"],
        })

    children = defaultdict(list)
    for edge in edges:
        if edge["type"] == "decomposes_to":
            children[edge["source"]].append(edge["target"])
    by_id = {node["id"]: node for node in nodes}

    def status(identifier: str, frame: int) -> str:
        node = by_id[identifier]
        if node["kind"] == "primitive":
            start, end = node["frame_span"]
            return "completed" if frame > end else "active" if frame >= start else "pending"
        values = [status(child, frame) for child in children[identifier]]
        if values and all(value == "completed" for value in values):
            return "completed"
        if any(value == "active" for value in values):
            return "active"
        return "pending"

    previous = {}
    concept_index = payload["scene_graph"].get("concept_index", {})
    mug_id = next(iter(concept_index.get("mug", concept_index.get("cup", []))), None)
    cabinet_id = next(iter(concept_index.get("cabinet", [])), None)
    machine_id = next(iter(concept_index.get("coffee_machine", [])), None)
    robot_id = next(iter(concept_index.get("robot", [])), None)
    scene_id = next(
        (node["id"] for node in payload["scene_graph"].get("nodes", [])
         if node.get("kind") == "scene"),
        "scene/kitchen",
    )
    part_ids = {
        edge["target"] for edge in payload["scene_graph"].get("edges", [])
        if edge["type"] in {"has_part", "hypothesized_part"}
    }
    top_level_ids = [
        node["id"] for node in payload["scene_graph"].get("nodes", [])
        if node.get("kind") == "entity" and node["id"] != mug_id
    ]
    static_hierarchy = [
        {"source": scene_id, "target": target, "type": "contains"}
        for target in top_level_ids
    ] + [
        {"source": edge["source"], "target": edge["target"], "type": "has_part"}
        for edge in payload["scene_graph"].get("edges", [])
        if edge["type"] in {"has_part", "hypothesized_part"}
        and edge["target"] in part_ids
    ]
    previous_dynamic_parent = None
    for index, frame_state in enumerate(payload["frames"]):
        frame_number = frame_state.get("frame", index)
        states = {node["id"]: status(node["id"], frame_number) for node in nodes}
        frame_state["task_states"] = [
            {"id": node["id"], "status": states[node["id"]]} for node in nodes
        ]
        frame_state["task_delta"] = [
            {"id": key, "from": previous.get(key), "to": value}
            for key, value in states.items() if previous.get(key) != value
        ]
        if frame_number <= 458:
            dynamic_parent = cabinet_id
        elif frame_number <= 600:
            dynamic_parent = robot_id
        else:
            dynamic_parent = machine_id
        hierarchy = list(static_hierarchy)
        if mug_id and dynamic_parent:
            hierarchy.append({
                "source": dynamic_parent, "target": mug_id,
                "type": "temporally_contains",
                "source_evidence": "simulator_gt_execution_phase",
            })
        frame_state["scene_hierarchy"] = hierarchy
        frame_state["scene_hierarchy_delta"] = (
            {
                "moved": [{
                    "entity": mug_id, "from": previous_dynamic_parent,
                    "to": dynamic_parent,
                }]
            }
            if dynamic_parent != previous_dynamic_parent else {"moved": []}
        )
        previous_dynamic_parent = dynamic_parent
        previous = states

    scene_by_id = {
        node["id"]: node for node in payload["scene_graph"].get("nodes", [])
    }
    grounding = []
    for step in steps:
        for concept_name in step["concepts"]:
            candidates = []
            for alias in CONCEPT_ALIASES.get(concept_name, (concept_name,)):
                candidates.extend(concept_index.get(alias, []))
            # A task argument denotes one persistent entity. Multiple detector
            # proposals are hypotheses for that identity, not simultaneous args.
            if not candidates:
                continue
            target = candidates[0]
            target_node = scene_by_id.get(target, {})
            hypothesis = target_node.get("observed") is False
            grounding.append({
                "type": "grounds_to", "source": step["id"], "target": target,
                "query": concept_name, "candidate_rank": 0,
                "status": (
                    "unobserved_hypothesis"
                    if hypothesis else "stable_gt_semantic_grounding"
                ),
                "confidence": 0.0 if hypothesis else 1.0,
                "selection_policy": "single_persistent_identity_per_task_argument",
                "persistence": "retain_through_occlusion",
            })
    payload["task_graph"] = {"nodes": nodes, "edges": edges}
    payload["scene_graph"]["grounding_edges"] = grounding
    payload["task_progress_contract"] = {
        "source": "successful_simulator_episode",
        "terminal_success": annotation["terminal_success"],
        "topology": "compact execution path; verification and recovery nodes omitted",
        "merge_policy": [
            "reach+grasp", "align+release", "reach+press",
        ],
        "grounding_policy": (
            "one persistent scene identity per task argument; retain through "
            "occlusion; fixture parts must belong to the grounded parent"
        ),
        "scene_hierarchy": (
            "kitchen→entities, fixture→parts, and temporal containment for "
            "manipulated objects"
        ),
        "deployment_note": "privileged GT is supervision only",
    }
    return payload
