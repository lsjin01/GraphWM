from graph_world_model.task.progress import add_temporal_task_progress


def state(predicate, arguments, truth):
    return {"predicate": predicate, "arguments": arguments, "truth": truth}


def test_task_progress_respects_hierarchical_precedence_and_effects():
    payload = {
        "task_graph": {
            "nodes": [
                {"id": "root", "kind": "instruction"},
                {"id": "phase/a", "kind": "phase"},
                {"id": "detect", "kind": "primitive",
                 "preconditions": [], "effects": ["visible(mug)"]},
                {"id": "phase/b", "kind": "phase"},
                {"id": "grasp", "kind": "primitive",
                 "preconditions": ["visible(mug)"],
                 "effects": ["held_by(mug,robot)"]},
                {"id": "recover", "kind": "recovery"},
            ],
            "edges": [
                {"type": "decomposes_to", "source": "root", "target": "phase/a"},
                {"type": "decomposes_to", "source": "phase/a", "target": "detect"},
                {"type": "decomposes_to", "source": "root", "target": "phase/b"},
                {"type": "decomposes_to", "source": "phase/b", "target": "grasp"},
                {"type": "decomposes_to", "source": "phase/b", "target": "recover"},
                {"type": "precedes", "source": "phase/a", "target": "phase/b"},
            ],
        },
        "frames": [
            {"world_state": [
                state("visible", ["mug"], "true"),
                state("held_by", ["mug", "robot"], "unknown"),
            ]},
            {"world_state": [
                state("visible", ["mug"], "true"),
                state("held_by", ["mug", "robot"], "true"),
            ]},
        ],
    }
    result = add_temporal_task_progress(payload)
    first = {item["id"]: item["status"] for item in result["frames"][0]["task_states"]}
    second = {item["id"]: item["status"] for item in result["frames"][1]["task_states"]}
    assert first["detect"] == "completed"
    assert first["grasp"] == "active"
    assert second["grasp"] == "completed"
    assert second["root"] == "completed"
    assert second["recover"] == "standby"
