"""Ground-truth metrics for the fused hierarchical task-scene graph."""

from __future__ import annotations

from .entity_fusion import concept


def evaluate_graph_structure(scene: dict, annotations: dict) -> dict:
    """Evaluate observed concepts, parent hierarchy, and task grounding."""
    nodes = scene["nodes"]
    node_by_id = {node["id"]: node for node in nodes}

    def observed(node: dict) -> bool:
        return (
            node.get("evidence_count", 0) > 0
            and node.get("task_grounding_eligible", True)
        )

    required_concepts = [concept(item) for item in annotations.get(
        "required_observed_concepts", []
    )]
    concept_results = {}
    for target in required_concepts:
        matches = [
            node for node in nodes
            if concept(node.get("label", "")) == target and observed(node)
        ]
        concept_results[target] = {
            "passed": bool(matches),
            "observed_ids": [node["id"] for node in matches],
        }

    parent_results = []
    for requirement in annotations.get("required_parent_relations", []):
        parent_label, part_label = (
            concept(requirement["parent"]), concept(requirement["part"])
        )
        matches = []
        for edge in scene.get("edges", []):
            if edge.get("type") != "has_part":
                continue
            parent = node_by_id.get(edge["source"], {})
            part = node_by_id.get(edge["target"], {})
            if (
                concept(parent.get("label", "")) == parent_label
                and concept(part.get("label", "")) == part_label
                and observed(parent)
                and observed(part)
            ):
                matches.append([parent["id"], part["id"]])
        parent_results.append({
            **requirement,
            "passed": bool(matches),
            "observed_pairs": matches,
        })

    grounding_results = []
    for requirement in annotations.get("required_task_groundings", []):
        expected = concept(requirement["concept"])
        matches = [
            edge for edge in scene.get("grounding_edges", [])
            if edge["source"] == requirement["task_id"]
            and concept(edge["query"]) == expected
            and edge["status"] == "observed_candidate"
            and observed(node_by_id.get(edge["target"], {}))
        ]
        grounding_results.append({
            **requirement,
            "passed": bool(matches),
            "observed_targets": [edge["target"] for edge in matches],
        })

    groups = {
        "observed_concepts": list(concept_results.values()),
        "parent_relations": parent_results,
        "task_groundings": grounding_results,
    }
    category_scores = {
        name: round(
            sum(item["passed"] for item in items) / len(items), 4
        ) if items else None
        for name, items in groups.items()
    }
    all_items = [item for items in groups.values() for item in items]
    return {
        "category_scores": category_scores,
        "overall_recall": round(
            sum(item["passed"] for item in all_items) / len(all_items), 4
        ) if all_items else None,
        "observed_concepts": concept_results,
        "parent_relations": parent_results,
        "task_groundings": grounding_results,
        "metric_scope": (
            "Graph-level GT recall. Box precision/recall is evaluated separately."
        ),
    }
