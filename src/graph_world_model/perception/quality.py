"""Self-consistency gates for deployment task-scene graph artifacts."""

from __future__ import annotations

from collections import Counter, defaultdict

from .entity_fusion import concept


def evaluate_fused_graph(payload: dict) -> dict:
    scene = payload["scene_graph"]
    task = payload.get("task_graph", {"nodes": []})
    node_by_id = {node["id"]: node for node in scene["nodes"]}
    required = sorted({
        concept(label)
        for node in task.get("nodes", [])
        for label in node.get("grounding", [])
    })
    edges_by_query = defaultdict(list)
    for edge in scene.get("grounding_edges", []):
        edges_by_query[concept(edge["query"])].append(edge)

    per_concept = {}
    for label in required:
        edges = edges_by_query[label]
        unique = {edge["target"]: edge for edge in edges}
        observed = {
            target: edge for target, edge in unique.items()
            if edge.get("status") == "observed_candidate"
        }
        per_concept[label] = {
            "candidate_count": len(unique),
            "observed_candidate_count": len(observed),
            "covered": bool(observed),
            "best_task_relevance": round(max(
                (edge.get("task_relevance_score", 0.0) for edge in observed.values()),
                default=0.0,
            ), 4),
        }

    unverified_targets = [
        edge for edge in scene.get("grounding_edges", [])
        if node_by_id.get(edge["target"], {}).get("task_grounding_eligible") is False
    ]
    entity_count = sum(
        node.get("kind") == "entity" for node in scene["nodes"]
    )
    observed_grounding_coverage = (
        sum(item["covered"] for item in per_concept.values()) / len(per_concept)
        if per_concept else 1.0
    )
    world_counts = Counter()
    for frame in payload.get("frames", []):
        for state in frame.get("world_state", []):
            world_counts[state["truth"]] += 1
    world_total = sum(world_counts.values())
    unknown_ratio = (
        world_counts["unknown"] / world_total if world_total else None
    )
    provenance = payload.get("provenance", {})
    simulator_free = not provenance.get(
        "simulator_identifiers_used_for_scene_identity", False
    )
    unsupported_identity_merges = [
        node["id"] for node in scene["nodes"]
        if node.get("kind") in {"entity", "part"}
        and node.get("identity_ambiguous_concept")
        and node.get("evidence_count", 0) > 1
        and node.get("identity_appearance_support", 0) < 1
    ]
    relation_records = [
        relation
        for frame in payload.get("frames", [])
        for relation in frame.get("relations", [])
    ]
    consensus_enabled = any(
        "relation_candidates" in frame for frame in payload.get("frames", [])
    )
    unsupported_relations = [
        [relation.get("source"), relation.get("type"), relation.get("target")]
        for relation in relation_records
        if consensus_enabled and (
            relation.get("verified") is not True
            or relation.get("verification_source") not in {
                "multi_view", "temporal_single_view"
            }
        )
    ]
    gates = {
        "scene_has_multiple_entities": entity_count >= 2,
        "observed_grounding_coverage_at_least_60pct": (
            observed_grounding_coverage >= .6
        ),
        "no_unverified_part_grounding": not unverified_targets,
        "simulator_identity_free": simulator_free,
        "no_unsupported_ambiguous_identity_merge": not unsupported_identity_merges,
        "no_unsupported_verified_relation": not unsupported_relations,
    }
    return {
        "format": "graph_world_model.deployment_quality.v1",
        "passed": all(gates.values()),
        "gates": gates,
        "metrics": {
            "scene_entity_count": entity_count,
            "required_concept_count": len(required),
            "observed_grounding_coverage": round(observed_grounding_coverage, 4),
            "unverified_grounding_count": len(unverified_targets),
            "unsupported_ambiguous_identity_merges": unsupported_identity_merges,
            "verified_relation_observation_count": len(relation_records),
            "unsupported_verified_relations": unsupported_relations,
            "world_state_counts": dict(world_counts),
            "world_state_unknown_ratio": (
                round(unknown_ratio, 4) if unknown_ratio is not None else None
            ),
        },
        "required_concepts": per_concept,
        "interpretation": (
            "Self-consistency gate only; ground-truth semantic precision and "
            "physical-relation accuracy require held-out annotations."
        ),
    }
