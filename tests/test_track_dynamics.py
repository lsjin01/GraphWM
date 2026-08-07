from graph_world_model.perception.track_dynamics import add_track_dynamics


def test_moving_interacting_candidate_ranks_above_static_distractor():
    nodes = [
        {
            "id": "cup-moving", "label": "cup", "camera": "right",
            "detector_score": .55,
        },
        {
            "id": "cup-static", "label": "cup", "camera": "right",
            "detector_score": .60,
        },
        {
            "id": "robot", "label": "robot arm", "camera": "right",
            "detector_score": .8,
        },
    ]
    frames = []
    for frame in range(8):
        shift = frame * .04
        frames.append({
            "frame": frame,
            "node_states": [
                {
                    "id": "cup-moving", "visible": True,
                    "bbox": [.1 + shift, .1, .2 + shift, .2],
                    "confidence": .9,
                },
                {
                    "id": "cup-static", "visible": True,
                    "bbox": [.75, .1, .85, .2], "confidence": .9,
                },
                {
                    "id": "robot", "visible": True,
                    "bbox": [.18 + shift, .1, .3 + shift, .25],
                    "confidence": .9,
                },
            ],
            "edges": [],
        })
    payload = add_track_dynamics({
        "graph": {"persistent_nodes": nodes, "frames": frames}
    })
    by_id = {
        node["id"]: node for node in payload["graph"]["persistent_nodes"]
    }
    assert (
        by_id["cup-moving"]["task_relevance_score"]
        > by_id["cup-static"]["task_relevance_score"]
    )
    assert by_id["cup-moving"]["track_dynamics"]["interaction_score"] > .5


def test_eye_in_hand_motion_is_discounted():
    def payload(camera):
        return {
            "graph": {
                "persistent_nodes": [{
                    "id": "cup", "label": "cup", "camera": camera,
                    "detector_score": .5,
                }],
                "frames": [{
                    "frame": frame,
                    "node_states": [{
                        "id": "cup", "visible": True,
                        "bbox": [.1 + frame * .05, .1, .2 + frame * .05, .2],
                        "confidence": .9,
                    }],
                    "edges": [],
                } for frame in range(6)],
            },
        }
    fixed = add_track_dynamics(payload("robot0_agentview_right"))
    hand = add_track_dynamics(payload("robot0_eye_in_hand"))
    fixed_score = fixed["graph"]["persistent_nodes"][0]["track_dynamics"]["motion_score"]
    hand_score = hand["graph"]["persistent_nodes"][0]["track_dynamics"]["motion_score"]
    assert hand_score < fixed_score
