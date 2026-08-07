"""Build scene-task graphs from open-vocabulary image detections.

This module intentionally has no dependency on RoboCasa fixture classes, MuJoCo
IDs, or privileged simulator state. Detector-specific code only needs to emit
the small :class:`Detection` contract below.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from itertools import combinations


DEFAULT_KITCHEN_VOCABULARY = (
    "robot arm", "robot gripper", "mug", "cup", "bowl", "plate", "utensil",
    "bottle", "jar", "container", "food item", "coffee machine", "appliance",
    "cabinet", "drawer", "countertop", "sink", "faucet", "microwave", "oven",
    "stove", "rack", "door", "handle", "button", "knob", "dispenser",
)

_STOPWORDS = {
    "a", "an", "and", "at", "from", "in", "into", "it", "of", "on", "the",
    "then", "to", "under", "with", "pick", "place", "press", "put", "open",
    "close", "move", "grasp", "start",
}

_SEMANTIC_GROUPS = (
    {"mug", "cup"},
    {"machine", "appliance", "grinder"},
    {"counter", "countertop", "surface"},
    {"gripper", "hand"},
    {"cabinet", "cupboard"},
    {"button", "switch", "control"},
)


@dataclass(frozen=True)
class Detection:
    """A detector observation. ``bbox`` is normalized xyxy in [0, 1]."""

    camera: str
    label: str
    bbox: tuple[float, float, float, float]
    score: float | None = None
    source: str = "open_vocab_detector"

    @classmethod
    def from_dict(cls, value: dict) -> "Detection":
        bbox = tuple(float(x) for x in value["bbox"])
        if len(bbox) != 4:
            raise ValueError("bbox must contain normalized xyxy coordinates")
        if not all(0.0 <= x <= 1.0 for x in bbox):
            raise ValueError("bbox coordinates must be in [0, 1]")
        score = value.get("score")
        return cls(
            camera=str(value["camera"]),
            label=canonical_label(value["label"]),
            bbox=bbox,
            score=None if score is None else float(score),
            source=str(value.get("source", "open_vocab_detector")),
        )


def canonical_label(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", label.lower())).strip()


def build_query_vocabulary(instruction: str) -> list[str]:
    """Combine a deployment-safe kitchen vocabulary with instruction phrases."""
    tokens = [
        token for token in re.findall(r"[a-z][a-z0-9_-]*", instruction.lower())
        if token not in _STOPWORDS and len(token) > 2
    ]
    phrases = re.findall(
        r"(?:the|a|an)\s+([a-z][a-z -]{1,35}?)(?=,|\.|\s+(?:from|under|on|in|and|to)\b)",
        instruction.lower(),
    )
    values = [*DEFAULT_KITCHEN_VOCABULARY, *tokens, *phrases]
    return list(dict.fromkeys(filter(None, (canonical_label(x) for x in values))))


def _node_id(detection: Detection, index: int) -> str:
    slug = detection.label.replace(" ", "_")
    return f"obs/{detection.camera}/{slug}/{index:02d}"


def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def _area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _inside(inner, outer, margin: float = 0.01) -> bool:
    return (
        inner[0] >= outer[0] - margin and inner[1] >= outer[1] - margin
        and inner[2] <= outer[2] + margin and inner[3] <= outer[3] + margin
        and _area(inner) < 0.75 * _area(outer)
    )


def _task_graph(instruction: str, scene_nodes: list[dict]) -> tuple[dict, list[dict]]:
    clauses = [
        part.strip(" .,") for part in re.split(r",\s*|\s+and\s+", instruction)
        if part.strip(" .,")
    ]
    nodes = [{"id": "task/root", "kind": "task", "label": instruction, "status": "active"}]
    edges, grounding = [], []
    previous = None
    for index, clause in enumerate(clauses):
        step_id = f"task/step/{index:02d}"
        nodes.append({"id": step_id, "kind": "step", "label": clause, "status": "unknown"})
        edges.append({"type": "decomposes_to", "source": "task/root", "target": step_id})
        if previous:
            edges.append({"type": "precedes", "source": previous, "target": step_id})
        previous = step_id
        clause_words = set(re.findall(r"[a-z]+", clause.lower())) - _STOPWORDS
        for node in scene_nodes:
            label_words = set(node.get("label", "").split())
            overlap = clause_words & label_words
            if overlap:
                grounding.append({
                    "type": "semantic_grounding_candidate",
                    "source": step_id,
                    "target": node["id"],
                    "confidence": len(overlap) / max(1, len(label_words)),
                })
    return {"nodes": nodes, "edges": edges}, grounding


def build_open_vocab_graph(
    detections: list[Detection],
    instruction: str,
    episode: int = 0,
    frame: int = 0,
) -> dict:
    """Construct an observation-only graph without simulator entity metadata."""
    # Generative detectors may repeat the same grounded phrase. Exact
    # observation duplicates are collapsed without using any simulator ID.
    unique = {
        (item.camera, canonical_label(item.label), item.bbox): item
        for item in detections
    }
    ordered = sorted(unique.values(), key=lambda item: (item.camera, item.label, item.bbox))
    cameras = sorted({item.camera for item in ordered})
    nodes = [
        {"id": f"camera/{camera}", "kind": "sensor", "label": camera}
        for camera in cameras
    ]
    edges: list[dict] = []
    indexed: list[tuple[str, Detection]] = []
    for index, detection in enumerate(ordered):
        node_id = _node_id(detection, index)
        indexed.append((node_id, detection))
        nodes.append({
            "id": node_id,
            "kind": "observation",
            "label": detection.label,
            "observation": asdict(detection),
        })
        edges.append({
            "type": "observed_in", "source": node_id,
            "target": f"camera/{detection.camera}",
        })

    for (left_id, left), (right_id, right) in combinations(indexed, 2):
        if left.camera != right.camera:
            if left.label == right.label:
                confidence = min(
                    left.score if left.score is not None else 0.5,
                    right.score if right.score is not None else 0.5,
                )
                edges.append({
                    "type": "same_entity_candidate", "source": left_id,
                    "target": right_id, "confidence": confidence,
                    "reason": "label_agreement_only; calibration_or_tracker_required",
                })
            continue
        if _inside(left.bbox, right.bbox):
            edges.append({
                "type": "inside_2d", "source": left_id, "target": right_id,
                "confidence": 0.65,
            })
        elif _inside(right.bbox, left.bbox):
            edges.append({
                "type": "inside_2d", "source": right_id, "target": left_id,
                "confidence": 0.65,
            })
        left_center, right_center = _center(left.bbox), _center(right.bbox)
        if abs(left_center[0] - right_center[0]) > 0.12:
            source, target = (
                (left_id, right_id) if left_center[0] < right_center[0]
                else (right_id, left_id)
            )
            edges.append({
                "type": "left_of_2d", "source": source, "target": target,
                "confidence": 0.6,
            })

    task_graph, grounding = _task_graph(instruction, nodes)
    return {
        "format_version": 3,
        "episode": episode,
        "frame": frame,
        "instruction": instruction,
        "query_vocabulary": build_query_vocabulary(instruction),
        "scene_graph": {"nodes": nodes, "edges": edges},
        "task_graph": task_graph,
        "grounding_edges": grounding,
        "observation_contract": {
            "deployment_inputs": ["multi_view_rgb_or_rgbd", "instruction", "proprioception"],
            "forbidden_inputs": ["fixture_class", "mujoco_id", "ground_truth_object_id"],
            "entity_policy": "camera-local observations; merge only after calibrated tracking",
            "unknown_policy": "add class-agnostic mask proposals and label unknown when unmatched",
        },
    }


def _expanded_words(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", canonical_label(text))) - _STOPWORDS
    expanded = set(words)
    for group in _SEMANTIC_GROUPS:
        if words & group:
            expanded.update(group)
    return expanded


def select_task_conditioned_subgraph(
    graph: dict,
    instruction: str | None = None,
    relevance_threshold: float = 0.45,
    max_observations: int = 16,
) -> dict:
    """Filter an observation graph for world-model input.

    The full graph remains unchanged. Direct instruction matches are retained,
    robot interaction context is forced in, and one-hop geometric/association
    context is added. Camera hubs never expand the selection.
    """
    instruction = instruction or graph["instruction"]
    instruction_words = _expanded_words(instruction)
    scene = graph["scene_graph"]
    node_by_id = {node["id"]: node for node in scene["nodes"]}
    scores: dict[str, float] = {}
    reasons: dict[str, list[str]] = {}

    for node in scene["nodes"]:
        if node["kind"] != "observation":
            continue
        label_words = _expanded_words(node.get("label", ""))
        overlap = label_words & instruction_words
        score = len(overlap) / max(1, len(label_words))
        label = canonical_label(node.get("label", ""))
        if label and label in canonical_label(instruction):
            score = 1.0
        if score >= relevance_threshold:
            scores[node["id"]] = score
            reasons[node["id"]] = ["instruction_semantic_match"]
        if label in {"robot arm", "gripper", "robot gripper"}:
            scores[node["id"]] = max(scores.get(node["id"], 0.0), 0.55)
            reasons.setdefault(node["id"], []).append("robot_interaction_context")

    direct_ids = set(scores)
    expansion_types = {"inside_2d", "same_entity_candidate"}
    for edge in scene["edges"]:
        if edge["type"] not in expansion_types:
            continue
        source, target = edge["source"], edge["target"]
        if source in direct_ids and node_by_id[target]["kind"] == "observation":
            scores.setdefault(target, 0.35)
            reasons.setdefault(target, []).append(f"one_hop:{edge['type']}")
        if target in direct_ids and node_by_id[source]["kind"] == "observation":
            scores.setdefault(source, 0.35)
            reasons.setdefault(source, []).append(f"one_hop:{edge['type']}")

    ranked = sorted(scores, key=lambda node_id: (-scores[node_id], node_id))
    selected_observations = set(ranked[:max_observations])
    selected = set(selected_observations)
    for edge in scene["edges"]:
        if edge["type"] == "observed_in" and edge["source"] in selected_observations:
            selected.add(edge["target"])
            reasons.setdefault(edge["target"], []).append("selected_observation_provenance")

    nodes = [node for node in scene["nodes"] if node["id"] in selected]
    edges = [
        edge for edge in scene["edges"]
        if edge["source"] in selected and edge["target"] in selected
    ]
    grounding = [
        edge for edge in graph["grounding_edges"] if edge["target"] in selected
    ]
    output = {
        **graph,
        "scene_graph": {"nodes": nodes, "edges": edges},
        "grounding_edges": grounding,
        "selection": {
            "method": "instruction_semantic_plus_one_hop_context",
            "instruction": instruction,
            "relevance_threshold": relevance_threshold,
            "max_observations": max_observations,
            "selected_from": len([
                node for node in scene["nodes"] if node["kind"] == "observation"
            ]),
            "selected_observations": len(selected_observations),
            "scores": {node_id: scores[node_id] for node_id in selected_observations},
            "reasons": {node_id: reasons[node_id] for node_id in selected},
        },
    }
    return output
