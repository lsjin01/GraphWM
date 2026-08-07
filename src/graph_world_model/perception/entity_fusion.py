"""Lift camera tracks into persistent, uncertainty-aware scene entities."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math
import re

from .relation_fusion import RelationConsensusTracker


ALIASES = {
    "mug": "cup",
    "red cup": "cup",
    "counter": "countertop",
    "robot arm": "robot",
    "robot gripper": "robot",
    "gripper": "robot",
}
PART_PARENTS = {
    "button": "coffee_machine",
    "dispenser": "coffee_machine",
    "gauge": "coffee_machine",
}
# These affordances are physically singular on one parent appliance. Multiple
# same-parent tracklets are alternative visual evidence, not extra scene nodes.
SINGLETON_PARTS = {"dispenser", "gauge"}


def concept(label: str) -> str:
    normalized = re.sub(r"\s+", " ", label.lower().replace("_", " ").strip())
    return ALIASES.get(normalized, normalized).replace(" ", "_")


def appearance_similarity(first: dict, second: dict) -> float | None:
    first_vector = first.get("appearance_embedding")
    second_vector = second.get("appearance_embedding")
    if (
        not first_vector or not second_vector
        or len(first_vector) != len(second_vector)
    ):
        return None
    denominator = math.sqrt(sum(value * value for value in first_vector)) * math.sqrt(
        sum(value * value for value in second_vector)
    )
    if denominator <= 0:
        return None
    return sum(
        left * right for left, right in zip(first_vector, second_vector)
    ) / denominator


def bbox_iou(first: list[float], second: list[float]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(
        0.0, second[3] - second[1]
    )
    return intersection / max(first_area + second_area - intersection, 1e-8)


def cluster_cross_camera(
    nodes: list[dict], minimum_appearance_similarity: float = .82
) -> list[list[dict]]:
    """Cluster cross-view instances without semantic-only identity collapse.

    A concept with at most one observation per camera is unambiguous and can
    be merged semantically. If any camera contains multiple instances,
    cross-view assignment requires CLIP appearance agreement.
    """
    groups = defaultdict(list)
    for node in nodes:
        groups[concept(node["label"])].append(node)
    clusters = []
    for _, observations in sorted(groups.items()):
        camera_counts = defaultdict(int)
        for observation in observations:
            camera_counts[observation["camera"]] += 1
        ambiguous = max(camera_counts.values(), default=0) > 1
        concept_clusters: list[list[dict]] = []
        for observation in sorted(
            observations,
            key=lambda item: (
                -item.get("task_relevance_score", item.get("detector_score", 0)),
                item["id"],
            ),
        ):
            candidates = []
            for cluster in concept_clusters:
                if any(item["camera"] == observation["camera"] for item in cluster):
                    continue
                similarities = [
                    similarity for item in cluster
                    if (similarity := appearance_similarity(item, observation)) is not None
                ]
                score = max(similarities, default=None)
                if not ambiguous or (
                    score is not None and score >= minimum_appearance_similarity
                ):
                    candidates.append((score if score is not None else -1.0, cluster))
            destination = max(candidates, key=lambda item: item[0])[1] if candidates else None
            if destination is None:
                concept_clusters.append([observation])
            else:
                destination.append(observation)
        clusters.extend(concept_clusters)
    return clusters


def build_fused_scene(cache: dict, task_graph: dict | None = None) -> dict:
    observations = cache["graph"]["persistent_nodes"]
    clusters = cluster_cross_camera(observations)
    concept_camera_counts = defaultdict(lambda: defaultdict(int))
    for observation in observations:
        concept_camera_counts[concept(observation["label"])][observation["camera"]] += 1

    def identity_metadata(cluster: list[dict]) -> dict:
        key = concept(cluster[0]["label"])
        ambiguous = max(concept_camera_counts[key].values(), default=0) > 1
        similarities = [
            similarity
            for index, first in enumerate(cluster)
            for second in cluster[index + 1:]
            if (similarity := appearance_similarity(first, second)) is not None
        ]
        if len(cluster) == 1 and ambiguous:
            source = "unresolved_multi_instance_hypothesis"
        elif ambiguous:
            source = "cross_camera_clip_appearance"
        else:
            source = "cross_camera_semantic_unique_per_view"
        return {
            "association_source": source,
            "identity_ambiguous_concept": ambiguous,
            "identity_appearance_support": len(similarities),
            "identity_confidence": round(min(similarities), 4) if similarities else (
                1.0 if len(cluster) == 1 else 0.5
            ),
        }

    root = {
        "id": "scene/kitchen",
        "kind": "scene",
        "label": "observed kitchen",
        "source": "open_vocab_multiview_fusion",
    }
    nodes, edges = [root], []
    observation_to_entity = {}
    concept_entities = defaultdict(list)
    concept_count = defaultdict(int)

    entity_clusters, part_clusters = [], []
    for cluster in clusters:
        key = concept(cluster[0]["label"])
        (part_clusters if key in PART_PARENTS else entity_clusters).append(cluster)

    for cluster in entity_clusters:
        key = concept(cluster[0]["label"])
        index = concept_count[key]
        concept_count[key] += 1
        entity_id = f"entity/{key}/{index:02d}"
        concept_entities[key].append(entity_id)
        nodes.append({
            "id": entity_id,
            "kind": "entity",
            "label": key.replace("_", " "),
            "persistent": True,
            "aliases": ["mug"] if key == "cup" else [],
            **identity_metadata(cluster),
            "association_confidence": round(
                sum(item.get("detector_score", 0) for item in cluster) / len(cluster), 4
            ),
            "task_relevance_score": round(
                sum(
                    item.get("task_relevance_score", item.get("detector_score", 0))
                    for item in cluster
                ) / len(cluster),
                4,
            ),
            "evidence_count": len(cluster),
            "cameras": sorted({item["camera"] for item in cluster}),
            "task_grounding_eligible": any(
                item.get("task_grounding_eligible", True) for item in cluster
            ),
            "semantic_statuses": sorted({
                item.get("semantic_status", "direct_detection") for item in cluster
            }),
        })
        edges.append({"type": "contains_entity", "source": root["id"], "target": entity_id})
        for observation in cluster:
            observation_to_entity[observation["id"]] = entity_id
            nodes.append({
                "id": observation["id"],
                "kind": "observation",
                "label": observation["label"],
                "observation": deepcopy(observation),
            })
            edges.append({
                "type": "evidence_from",
                "source": entity_id,
                "target": observation["id"],
                "camera": observation["camera"],
            })

    def observed_parent_for_part(cluster: list[dict], parent_key: str) -> str | None:
        """Resolve a part to the parent observation that produced its crop."""
        scored = []
        for part in cluster:
            expected_bbox = part.get("parent_anchor_bbox_px")
            if not expected_bbox:
                continue
            for parent in observations:
                if (
                    concept(parent["label"]) != parent_key
                    or parent["camera"] != part["camera"]
                    or not parent.get("anchor_bbox_px")
                ):
                    continue
                score = bbox_iou(expected_bbox, parent["anchor_bbox_px"])
                if score >= .30 and parent["id"] in observation_to_entity:
                    scored.append((score, observation_to_entity[parent["id"]]))
        if scored:
            totals = defaultdict(float)
            for score, identifier in scored:
                totals[identifier] += score
            return max(totals.items(), key=lambda item: item[1])[0]
        candidates = concept_entities[parent_key]
        return candidates[0] if len(candidates) == 1 else None

    resolved_part_clusters: list[tuple[list[dict], str | None, bool]] = []
    singleton_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for cluster in part_clusters:
        key = concept(cluster[0]["label"])
        parent_key = PART_PARENTS[key]
        parent_id = observed_parent_for_part(cluster, parent_key)
        if parent_id is not None and key in SINGLETON_PARTS:
            singleton_groups[(parent_id, key)].extend(cluster)
        else:
            resolved_part_clusters.append((cluster, parent_id, False))
    resolved_part_clusters.extend(
        (cluster, parent_id, len(cluster) > 1)
        for (parent_id, _), cluster in singleton_groups.items()
    )

    # A part is attached only if its parent entity was visually observed.
    for cluster, parent_id, singleton_fused in resolved_part_clusters:
        key = concept(cluster[0]["label"])
        parent_key = PART_PARENTS[key]
        if parent_id is None:
            index = concept_count[f"unassigned/part/{key}"]
            concept_count[f"unassigned/part/{key}"] += 1
            part_id = f"scene/kitchen/unassigned_part/{key}/{index:02d}"
            concept_entities[key].append(part_id)
            nodes.append({
                "id": part_id,
                "kind": "part",
                "label": key,
                "persistent": True,
                "association_source": (
                    "orphan_part_without_observed_parent"
                    if not concept_entities[parent_key]
                    else "unresolved_ambiguous_parent"
                ),
                "association_confidence": round(
                    sum(item.get("detector_score", 0) for item in cluster)
                    / len(cluster),
                    4,
                ),
                "task_relevance_score": 0.0,
                "evidence_count": len(cluster),
                "cameras": sorted({item["camera"] for item in cluster}),
                "task_grounding_eligible": False,
                "semantic_statuses": ["unassigned_orphan_part"],
            })
            edges.append({
                "type": "unassigned_part_evidence",
                "source": root["id"],
                "target": part_id,
            })
            for observation in cluster:
                observation_to_entity[observation["id"]] = part_id
                nodes.append({
                    "id": observation["id"],
                    "kind": "observation",
                    "label": observation["label"],
                    "observation": deepcopy(observation),
                })
                edges.append({
                    "type": "evidence_from",
                    "source": part_id,
                    "target": observation["id"],
                    "camera": observation["camera"],
                })
            continue
        index = concept_count[f"{parent_key}/part/{key}"]
        concept_count[f"{parent_key}/part/{key}"] += 1
        part_id = f"{parent_id}/part/{key}/{index:02d}"
        concept_entities[key].append(part_id)
        identity = identity_metadata(cluster)
        if singleton_fused:
            identity.update({
                "association_source": "same_parent_singleton_affordance",
                "identity_ambiguous_concept": False,
            })
        nodes.append({
            "id": part_id,
            "kind": "part",
            "label": key,
            "persistent": True,
            **identity,
            "parent_association_source": "observed_parent_concept",
            "singleton_part_evidence_fused": singleton_fused,
            "association_confidence": round(
                sum(item.get("detector_score", 0) for item in cluster) / len(cluster), 4
            ),
            "task_relevance_score": round(
                sum(
                    item.get("task_relevance_score", item.get("detector_score", 0))
                    for item in cluster
                ) / len(cluster),
                4,
            ),
            "evidence_count": len(cluster),
            "cameras": sorted({item["camera"] for item in cluster}),
            "task_grounding_eligible": any(
                item.get("task_grounding_eligible", True) for item in cluster
            ),
            "semantic_statuses": sorted({
                item.get("semantic_status", "direct_detection") for item in cluster
            }),
        })
        edges.append({"type": "has_part", "source": parent_id, "target": part_id})
        for observation in cluster:
            observation_to_entity[observation["id"]] = part_id
            nodes.append({
                "id": observation["id"],
                "kind": "observation",
                "label": observation["label"],
                "observation": deepcopy(observation),
            })
            edges.append({
                "type": "evidence_from",
                "source": part_id,
                "target": observation["id"],
                "camera": observation["camera"],
            })

    grounding_edges = []
    if task_graph:
        requested = {
            concept(label)
            for task_node in task_graph.get("nodes", [])
            for label in task_node.get("grounding", [])
        }
        # Materialize missing root entities first so missing parts can attach to
        # an explicit uncertain parent regardless of lexical processing order.
        for key in sorted(requested - set(PART_PARENTS)):
            eligible_existing = [
                identifier for identifier in concept_entities[key]
                if next(node for node in nodes if node["id"] == identifier).get(
                    "task_grounding_eligible", True
                )
            ]
            if eligible_existing:
                continue
            hypothesis_id = f"entity/{key}/hypothesis"
            nodes.append({
                "id": hypothesis_id,
                "kind": "entity",
                "label": key.replace("_", " "),
                "persistent": True,
                "observed": False,
                "association_source": "task_conditioned_unobserved_hypothesis",
                "association_confidence": 0.0,
                "task_relevance_score": 0.0,
                "evidence_count": 0,
                "cameras": [],
                "task_grounding_eligible": True,
            })
            edges.append({
                "type": "hypothesized_entity",
                "source": root["id"],
                "target": hypothesis_id,
            })
            concept_entities[key].append(hypothesis_id)

        for key in sorted(requested & set(PART_PARENTS)):
            eligible_existing = [
                identifier for identifier in concept_entities[key]
                if next(node for node in nodes if node["id"] == identifier).get(
                    "task_grounding_eligible", True
                )
            ]
            if eligible_existing:
                continue
            parent_key = PART_PARENTS[key]
            if concept_entities[parent_key]:
                hypothesis_id = f"{concept_entities[parent_key][0]}/part/{key}/hypothesis"
                nodes.append({
                    "id": hypothesis_id,
                    "kind": "part",
                    "label": key,
                    "persistent": True,
                    "observed": False,
                    "association_source": "task_conditioned_unobserved_hypothesis",
                    "association_confidence": 0.0,
                    "task_relevance_score": 0.0,
                    "evidence_count": 0,
                    "cameras": [],
                    "task_grounding_eligible": True,
                })
                edges.append({
                    "type": "hypothesized_part",
                    "source": concept_entities[parent_key][0],
                    "target": hypothesis_id,
                })
                concept_entities[key].append(hypothesis_id)

        for task_node in task_graph.get("nodes", []):
            for raw_label in task_node.get("grounding", []):
                key = concept(raw_label)
                candidates = [
                    identifier for identifier in concept_entities.get(key, [])
                    if next(node for node in nodes if node["id"] == identifier).get(
                        "task_grounding_eligible", True
                    )
                ]
                candidates.sort(
                    key=lambda identifier: next(
                        node for node in nodes if node["id"] == identifier
                    ).get("task_relevance_score", 0.0),
                    reverse=True,
                )
                for rank, target in enumerate(candidates):
                    target_node = next(node for node in nodes if node["id"] == target)
                    grounding_edges.append({
                        "type": "grounds_to",
                        "source": task_node["id"],
                        "target": target,
                        "query": raw_label,
                        "candidate_rank": rank,
                        "status": (
                            "observed_candidate"
                            if target_node.get("evidence_count", 0) else "unobserved_hypothesis"
                        ),
                        "confidence": target_node.get("association_confidence", 0.0),
                        "task_relevance_score": target_node.get(
                            "task_relevance_score", 0.0
                        ),
                        "ranking_source": "episode_track_dynamics+semantic_confidence",
                    })

    fused_frames = []
    previous = set()
    relation_tracker = RelationConsensusTracker()
    for frame in cache["graph"]["frames"]:
        observation_states = {state["id"]: state for state in frame["node_states"]}
        entity_states = []
        for entity in (
            node for node in nodes if node["kind"] in {"entity", "part"}
        ):
            evidence = [
                edge["target"] for edge in edges
                if edge["type"] == "evidence_from" and edge["source"] == entity["id"]
            ]
            states = [
                observation_states[item] for item in evidence
                if item in observation_states and observation_states[item]["visible"]
            ]
            entity_states.append({
                "id": entity["id"],
                "visible": bool(states),
                "confidence": round(max(
                    (state.get("confidence", 0.0) for state in states), default=0.0
                ), 4),
                "visible_cameras": sorted({
                    next(
                        node["observation"]["camera"] for node in nodes
                        if node["id"] == state["id"]
                    )
                    for state in states
                }),
                "evidence_ids": [state["id"] for state in states],
                "observation_states": [
                    {
                        **state,
                        "camera": next(
                            node["observation"]["camera"] for node in nodes
                            if node["id"] == state["id"]
                        ),
                    }
                    for state in states
                ],
            })
        relation_support = defaultdict(set)
        for source, relation, target in frame["edges"]:
            fused_source = observation_to_entity.get(source)
            fused_target = observation_to_entity.get(target)
            if not fused_source or not fused_target or fused_source == fused_target:
                continue
            camera = next(
                node["observation"]["camera"] for node in nodes if node["id"] == source
            )
            relation_support[(fused_source, relation, fused_target)].add(camera)
        visible_entities = {
            state["id"] for state in entity_states if state["visible"]
        }
        relation_candidates, relations = relation_tracker.update(
            relation_support, visible_entities=visible_entities
        )
        current = {(item["source"], item["type"], item["target"]) for item in relations}
        fused_frames.append({
            "frame": frame["frame"],
            "time_sec": frame["time_sec"],
            "entity_states": entity_states,
            "relation_candidates": relation_candidates,
            "relations": relations,
            "relation_delta": {
                "added": [list(item) for item in sorted(current - previous)],
                "removed": [list(item) for item in sorted(previous - current)],
            },
            "control_state": deepcopy(frame.get("control_state", {})),
        })
        previous = current

    return {
        "nodes": nodes,
        "edges": edges,
        "grounding_edges": grounding_edges,
        "observation_to_entity": observation_to_entity,
        "concept_index": dict(concept_entities),
        "frames": fused_frames,
        "hierarchy_contract": {
            "levels": ["scene", "entity", "part", "observation"],
            "identity_policy": (
                "unique-per-view concepts use semantic fusion; ambiguous multi-instance "
                "concepts require CLIP appearance agreement; never merge same-view tracks"
            ),
            "uncertainty_policy": "ambiguous task referents remain ranked candidates",
            "missing_part_policy": "task-conditioned hypothesis with zero visual confidence",
            "relation_policy": (
                "RGB 2D relation candidates require agreement from at least two "
                "cameras or three consecutive frames; verified relations persist "
                "through occlusion and expire only after observable contradictory "
                "evidence, while retaining explicit evidence metadata"
            ),
            "metric_geometry_status": (
                "unavailable without camera calibration and depth; 2D relations "
                "must not be interpreted as metric 3D geometry"
            ),
        },
    }
