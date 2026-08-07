from graph_world_model.perception.task_transition_grounding import (
    associate_transition_detections,
    task_transition_queries,
)


TASK = {
    "nodes": [
        {"id": "phase", "kind": "phase", "label": "Position"},
        {
            "id": "align", "kind": "primitive", "label": "Align",
            "grounding": ["mug", "dispenser"],
        },
    ],
    "edges": [{"type": "decomposes_to", "source": "phase", "target": "align"}],
}


def test_queries_are_rebuilt_when_active_leaf_changes():
    frames = [
        {"frame": 0, "time_sec": 0, "task_states": [
            {"id": "phase", "status": "active"},
            {"id": "align", "status": "pending"},
        ]},
        {"frame": 3, "time_sec": .15, "task_states": [
            {"id": "phase", "status": "active"},
            {"id": "align", "status": "active"},
        ]},
    ]
    events = task_transition_queries(TASK, frames)
    assert len(events) == 1
    assert events[0]["frame"] == 3
    assert events[0]["vocabulary"] == ["cup", "dispenser", "coffee machine"]
    assert events[0]["target_vocabulary"] == ["cup", "dispenser"]


def test_redetection_refreshes_persistent_task_scene_edge():
    event = {
        "frame": 3, "time_sec": .15, "active_task_ids": ["align"],
        "vocabulary": ["cup"], "detector_queries": [], "query_to_label": {},
        "trigger": "active_task_leaf_changed",
    }
    scene = {"nodes": [{
        "id": "entity/cup/00", "kind": "entity", "label": "cup",
        "observed": True, "task_relevance_score": .8,
    }]}
    result = associate_transition_detections(
        event,
        {"eye": [{"label": "cup", "score": .9, "bbox_px": [1, 2, 3, 4]}]},
        scene,
    )
    assert result["grounding_edges"][0]["target"] == "entity/cup/00"
    assert result["grounding_edges"][0]["status"] == "redetected"
    assert result["grounding_edges"][0]["updated_at_frame"] == 3
