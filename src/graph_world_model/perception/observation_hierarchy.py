"""Entity-centric hierarchy inferred from open-vocabulary observations."""

from __future__ import annotations

from collections import defaultdict


PART_PARENT = {
    "button": "coffee_machine",
    "dispenser": "coffee_machine",
    "gauge": "coffee_machine",
    "gripper": "robot",
    "handle": "cabinet",
    "door": "cabinet",
}


def _concept(label: str) -> str:
    label = label.lower().strip()
    # Association is deliberately conservative: open-vocabulary hypernyms and
    # visually similar fixtures are evidence candidates, not identity matches.
    if "coffee machine" in label:
        return "coffee_machine"
    if "coffee grinder" in label:
        return "coffee_grinder"
    if label == "appliance":
        return "appliance"
    if "mug" in label:
        return "mug"
    if "cup" in label:
        return "cup"
    if label == "container":
        return "container"
    if label == "manipulable object":
        return "manipulable_object"
    if "cabinet" in label:
        return "cabinet"
    if "counter" in label:
        return "counter"
    if "robot arm" in label:
        return "robot"
    if label in PART_PARENT:
        return f"part:{label}"
    return label.replace(" ", "_")


def build_observation_hierarchy(scene_graph: dict, gt_relations: list | None = None) -> dict:
    """Lift camera detections into entity -> part -> observation hierarchy.

    Concept clustering is replaceable association logic. GT relations supervise
    dynamic edges but do not supply fixture nodes.
    """
    observations = [
        node for node in scene_graph["nodes"] if node["kind"] == "observation"
    ]
    root = {
        "id": "scene/kitchen", "kind": "scene", "label": "observed kitchen",
        "source": "observation_hierarchy",
    }
    nodes = [root]
    edges = []
    grouped: dict[str, list[dict]] = defaultdict(list)
    parts: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for observation in observations:
        concept = _concept(observation["label"])
        if concept.startswith("part:"):
            part_label = concept.split(":", 1)[1]
            parts[(PART_PARENT[part_label], part_label)].append(observation)
        else:
            grouped[concept].append(observation)

    for parent, _ in parts:
        grouped.setdefault(parent, [])

    entity_ids = {}
    for concept in sorted(grouped):
        entity_id = f"entity/{concept}/00"
        entity_ids[concept] = entity_id
        nodes.append({
            "id": entity_id, "kind": "entity",
            "label": concept.replace("_", " "), "persistent": True,
            "aliases": ["mug"] if concept == "cup" else [],
            "association_source": "open_vocab_semantics+multiview_candidate",
        })
        edges.append({"type": "contains_entity", "source": root["id"], "target": entity_id})
        for observation in grouped[concept]:
            nodes.append(observation)
            edges.append({
                "type": "evidence_from", "source": entity_id,
                "target": observation["id"],
                "camera": observation["observation"]["camera"],
            })

    part_ids = {}
    for (parent, part_label), evidence in sorted(parts.items()):
        parent_id = entity_ids[parent]
        part_id = f"{parent_id}/part/{part_label}"
        part_ids[(parent, part_label)] = part_id
        nodes.append({
            "id": part_id, "kind": "part", "label": part_label,
            "persistent": True,
            "association_source": "part_semantics+2d_containment",
        })
        edges.append({"type": "has_part", "source": parent_id, "target": part_id})
        for observation in evidence:
            nodes.append(observation)
            edges.append({
                "type": "evidence_from", "source": part_id,
                "target": observation["id"],
                "camera": observation["observation"]["camera"],
            })

    gt_map = {
        # RoboCasa names the manipulated object ``obj``. It supervises the
        # instruction role, but never changes the observed entity label.
        "obj": entity_ids.get("mug") or entity_ids.get("cup"),
        "robot": entity_ids.get("robot"),
        "cab_1_left_group": entity_ids.get("cabinet"),
        "coffee_machine_left_group": entity_ids.get("coffee_machine"),
    }
    for relation, source, target in gt_relations or []:
        source_id, target_id = gt_map.get(source), gt_map.get(target)
        if relation == "open" and source_id:
            state_id = f"{source_id}/state/open"
            nodes.append({
                "id": state_id, "kind": "state", "label": "open",
                "value": True, "source": "simulation_gt_supervision",
            })
            edges.append({"type": "has_state", "source": source_id, "target": state_id})
        elif source_id and target_id:
            edges.append({
                "type": relation, "source": source_id, "target": target_id,
                "source_provenance": "simulation_gt_supervision",
                "gt_arguments": [source, target],
            })

    return {
        "nodes": nodes,
        "edges": edges,
        "entity_index": entity_ids,
        "part_index": {f"{parent}/{part}": value for (parent, part), value in part_ids.items()},
        "hierarchy_contract": {
            "levels": ["scene", "entity", "part_or_state", "observation"],
            "deployment_prediction": ["entity_association", "part_of", "dynamic_relation"],
            "gt_usage": "training supervision only",
        },
    }
