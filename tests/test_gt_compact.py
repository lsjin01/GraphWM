from graph_world_model.task.gt_compact import build_compact_gt_task_episode


def test_compact_gt_path_visits_every_step_and_finishes():
    payload = {
        "instruction": "do task",
        "scene_graph": {"concept_index": {}, "grounding_edges": []},
        "frames": [{"frame": frame} for frame in range(6)],
    }
    annotation = {
        "terminal_success": {"first_reward_frame": 5, "done_frame": 5},
        "compact_gt_task_path": [
            {"id": "task/primitive/a", "label": "a", "phase": "p1",
             "atomic": "x", "start": 0, "end": 2, "concepts": []},
            {"id": "task/primitive/b", "label": "b", "phase": "p2",
             "atomic": "x", "start": 3, "end": 4, "concepts": []},
        ],
    }
    result = build_compact_gt_task_episode(payload, annotation)
    assert not any(
        node["kind"] in {"verification", "recovery"}
        for node in result["task_graph"]["nodes"]
    )
    active = [
        [item["id"] for item in frame["task_states"] if item["status"] == "active"]
        for frame in result["frames"]
    ]
    assert "task/primitive/a" in active[0]
    assert "task/primitive/b" in active[3]
    assert all(item["status"] == "completed" for item in result["frames"][5]["task_states"])


def test_grounding_selects_one_identity_and_resolves_mug_alias():
    payload = {
        "instruction": "press button",
        "scene_graph": {
            "nodes": [
                {"id": "cup/0", "kind": "entity"},
                {"id": "button/0", "kind": "part"},
                {"id": "button/1", "kind": "part"},
            ],
            "concept_index": {
                "cup": ["cup/0"], "button": ["button/0", "button/1"],
            },
        },
        "frames": [{"frame": 0}],
    }
    annotation = {
        "terminal_success": {"first_reward_frame": 1, "done_frame": 1},
        "compact_gt_task_path": [
            {"id": "task/primitive/a", "label": "a", "phase": "p",
             "atomic": "x", "start": 0, "end": 0,
             "concepts": ["mug", "button"]},
        ],
    }
    result = build_compact_gt_task_episode(payload, annotation)
    targets = [
        edge["target"] for edge in result["scene_graph"]["grounding_edges"]
    ]
    assert targets == ["cup/0", "button/0"]
