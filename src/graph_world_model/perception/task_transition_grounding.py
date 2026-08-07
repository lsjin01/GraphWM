"""Task-transition-driven detector querying and persistent graph grounding."""

from __future__ import annotations

from collections import defaultdict

from .grounded_sam2 import ALIASES, detection_queries


LEAF_KINDS = {"primitive", "verification", "recovery"}
PART_CONTEXT = {
    "button": "coffee machine",
    "dispenser": "coffee machine",
    "knob": "coffee machine",
    "handle": "cabinet",
}


def canonical_concept(label: str) -> str:
    return ALIASES.get(label.strip().lower().replace("-", " "), label.strip().lower())


def task_transition_queries(task_graph: dict, frames: list[dict]) -> list[dict]:
    """Create a fresh detector query event whenever the active leaf set changes."""
    by_id = {node["id"]: node for node in task_graph.get("nodes", [])}
    previous: tuple[str, ...] = ()
    events = []
    for frame in frames:
        states = {item["id"]: item["status"] for item in frame["task_states"]}
        active = tuple(sorted(
            node_id for node_id, status in states.items()
            if status == "active"
            and by_id.get(node_id, {}).get("kind") in LEAF_KINDS
        ))
        if active == previous:
            continue
        previous = active
        if not active:
            continue
        target_vocabulary = []
        vocabulary = []
        for node_id in active:
            for raw_label in by_id[node_id].get("grounding", []):
                label = canonical_concept(raw_label)
                target_vocabulary.append(label)
                vocabulary.append(label)
                if label in PART_CONTEXT:
                    vocabulary.append(PART_CONTEXT[label])
        vocabulary = list(dict.fromkeys(vocabulary))
        target_vocabulary = list(dict.fromkeys(target_vocabulary))
        queries, query_to_label = detection_queries(vocabulary, descriptive=True)
        events.append({
            "frame": frame["frame"],
            "time_sec": frame["time_sec"],
            "active_task_ids": list(active),
            "vocabulary": vocabulary,
            "target_vocabulary": target_vocabulary,
            "detector_queries": queries,
            "query_to_label": query_to_label,
            "trigger": "active_task_leaf_changed",
        })
    return events


def associate_transition_detections(
    event: dict,
    detections_by_camera: dict[str, list[dict]],
    scene_graph: dict,
) -> dict:
    """Associate transition detections with persistent entities and refresh edges."""
    nodes = {
        node["id"]: node for node in scene_graph.get("nodes", [])
        if node.get("kind") in {"entity", "part"}
    }
    concept_index: dict[str, list[str]] = defaultdict(list)
    for node_id, node in nodes.items():
        concept_index[canonical_concept(node["label"])].append(node_id)
        for alias in node.get("aliases", []):
            concept_index[canonical_concept(alias)].append(node_id)

    detections = []
    for camera, camera_detections in detections_by_camera.items():
        for detection in camera_detections:
            if detection.get("task_grounding_eligible", True) is False:
                continue
            detections.append({**detection, "camera": camera})

    associations = []
    refreshed_edges = []
    for task_id in event["active_task_ids"]:
        for query in event.get("target_vocabulary", event["vocabulary"]):
            matching = [
                item for item in detections
                if canonical_concept(item["label"]) == query
            ]
            targets = concept_index.get(query, [])
            targets.sort(
                key=lambda node_id: (
                    nodes[node_id].get("observed", True),
                    nodes[node_id].get("task_relevance_score", 0.0),
                ),
                reverse=True,
            )
            target = targets[0] if targets else f"entity/{query.replace(' ', '_')}/runtime"
            if matching:
                best = max(matching, key=lambda item: item.get("score", 0.0))
                status = "redetected"
                confidence = best.get("score", 0.0)
                associations.append({
                    "query": query,
                    "target": target,
                    "camera": best["camera"],
                    "bbox_px": best["bbox_px"],
                    "confidence": confidence,
                    "association_source": "task_transition_open_vocab_label",
                })
            else:
                status = "persistent_memory" if targets else "unobserved_hypothesis"
                confidence = nodes.get(target, {}).get("association_confidence", 0.0)
            refreshed_edges.append({
                "type": "grounds_to",
                "source": task_id,
                "target": target,
                "query": query,
                "status": status,
                "confidence": round(float(confidence), 4),
                "updated_at_frame": event["frame"],
                "update_source": "task_transition_redetection",
            })
    return {
        **event,
        "detections_by_camera": detections_by_camera,
        "associations": associations,
        "grounding_edges": refreshed_edges,
    }
