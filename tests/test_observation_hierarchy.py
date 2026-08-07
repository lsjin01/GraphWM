from graph_world_model.perception.observation_hierarchy import build_observation_hierarchy


def _observation(index, label, camera="left"):
    return {
        "id": f"obs/{index}", "kind": "observation", "label": label,
        "observation": {"camera": camera, "bbox": [0.1, 0.1, 0.5, 0.5]},
    }


def test_entity_part_observation_hierarchy():
    flat = {"nodes": [
        _observation(0, "coffee machine", "wrist"),
        _observation(1, "coffee grinder", "left"),
        _observation(2, "button", "wrist"),
        _observation(3, "red cup", "wrist"),
    ], "edges": []}
    hierarchy = build_observation_hierarchy(flat)
    kinds = {node["kind"] for node in hierarchy["nodes"]}
    assert {"scene", "entity", "part", "observation"} <= kinds
    coffee = hierarchy["entity_index"]["coffee_machine"]
    evidence = [
        edge for edge in hierarchy["edges"]
        if edge["type"] == "evidence_from" and edge["source"] == coffee
    ]
    assert len(evidence) == 1
    assert "coffee_grinder" in hierarchy["entity_index"]
    assert hierarchy["entity_index"]["cup"] != hierarchy["entity_index"]["coffee_machine"]
    cup = next(node for node in hierarchy["nodes"] if node["id"] == hierarchy["entity_index"]["cup"])
    assert "mug" in cup["aliases"]
    assert hierarchy["part_index"]["coffee_machine/button"].startswith(coffee)
