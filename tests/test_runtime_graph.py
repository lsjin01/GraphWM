from graph_world_model.task.runtime import (
    annotate_runtime_status,
    build_sparse_runtime_graph,
)


def test_runtime_status_keeps_recovery_standby():
    task = {
        "nodes": [
            {"id": "task/instruction", "kind": "instruction"},
            {"id": "task/phase/position_mug", "kind": "phase"},
            {"id": "task/primitive/transport_mug", "kind": "primitive"},
            {"id": "task/recovery/realign_mug", "kind": "recovery"},
        ],
        "edges": [
            {"type": "decomposes_to", "source": "task/instruction", "target": "task/phase/position_mug"},
            {"type": "decomposes_to", "source": "task/phase/position_mug", "target": "task/primitive/transport_mug"},
            {"type": "decomposes_to", "source": "task/phase/position_mug", "target": "task/recovery/realign_mug"},
        ],
    }
    result = annotate_runtime_status(task, completed_phase="missing")
    statuses = {node["id"]: node["status"] for node in result["nodes"]}
    assert statuses["task/primitive/transport_mug"] == "ready"
    assert statuses["task/recovery/realign_mug"] == "standby"


def test_sparse_graph_drops_observations_and_inactive_recovery():
    scene = {
        "nodes": [
            {"id": "scene/kitchen", "kind": "scene", "label": "kitchen"},
            {"id": "entity/cup/00", "kind": "entity", "label": "cup"},
            {"id": "obs/0", "kind": "observation", "label": "red cup"},
        ],
        "edges": [
            {"type": "contains_entity", "source": "scene/kitchen", "target": "entity/cup/00"},
            {"type": "evidence_from", "source": "entity/cup/00", "target": "obs/0"},
        ],
    }
    task = {
        "nodes": [
            {"id": "task/instruction", "kind": "instruction"},
            {"id": "task/phase/position_mug", "kind": "phase"},
            {"id": "task/primitive/transport_mug", "kind": "primitive",
             "grounding_ids": ["entity/cup/00"]},
            {"id": "task/recovery/realign_mug", "kind": "recovery"},
        ],
        "edges": [
            {"type": "decomposes_to", "source": "task/instruction", "target": "task/phase/position_mug"},
            {"type": "decomposes_to", "source": "task/phase/position_mug", "target": "task/primitive/transport_mug"},
            {"type": "decomposes_to", "source": "task/phase/position_mug", "target": "task/recovery/realign_mug"},
        ],
    }
    result = build_sparse_runtime_graph(scene, task)
    assert all(node["kind"] != "observation" for node in result["scene_graph"]["nodes"])
    assert all(node["kind"] != "recovery" for node in result["task_graph"]["nodes"])
    assert len(result["provenance"]["observation_evidence"]) == 1
