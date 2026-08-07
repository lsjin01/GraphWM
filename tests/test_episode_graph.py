from graph_world_model.perception.episode_graph import build_episode_observation_graph


def _frame(frame, label):
    return {
        "episode": 0,
        "frame": frame,
        "scene_graph": {
            "nodes": [{
                "id": "obs/left/item/00",
                "kind": "observation",
                "label": label,
                "observation": {"camera": "left", "bbox": [0, 0, 1, 1]},
            }],
            "edges": [],
        },
    }


def test_episode_graph_keeps_temporal_observation_provenance():
    graph = build_episode_observation_graph([_frame(0, "cup"), _frame(10, "button")])
    observations = [node for node in graph["nodes"] if node["kind"] == "observation"]
    assert len(observations) == 2
    assert {node["observation"]["frame"] for node in observations} == {0, 10}
    assert graph["temporal_scope"]["frame_count"] == 2
