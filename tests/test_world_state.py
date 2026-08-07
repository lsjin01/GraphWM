from graph_world_model.perception.world_state import (
    infer_world_state_frame,
    task_predicate_queries,
)


def test_task_queries_are_deduplicated():
    task = {"nodes": [{
        "grounding": ["mug"],
        "preconditions": ["visible(mug)"],
        "effects": ["held_by(mug,robot)"],
    }]}
    assert task_predicate_queries(task) == [
        ("held_by", ("mug", "robot")),
        ("visible", ("mug",)),
    ]


def test_visual_predicates_preserve_unprovable_as_unknown():
    scene = {
        "concept_index": {
            "cup": ["cup"], "robot": ["robot"],
            "button": ["button"], "dispenser": ["dispenser"],
        },
        "nodes": [
            {"id": "cup", "evidence_count": 1},
            {"id": "robot", "evidence_count": 1},
            {"id": "button", "evidence_count": 1},
            {"id": "dispenser", "evidence_count": 0},
        ],
    }
    frame = {"entity_states": [
        {
            "id": "cup", "visible": True, "confidence": .9,
            "observation_states": [{
                "id": "cup-eye", "camera": "eye", "bbox": [.1, .1, .2, .2],
                "confidence": .9,
            }],
        },
        {
            "id": "robot", "visible": True, "confidence": .8,
            "observation_states": [{
                "id": "robot-eye", "camera": "eye", "bbox": [.2, .1, .3, .2],
                "confidence": .8,
            }],
        },
        {"id": "button", "visible": False, "observation_states": []},
        {"id": "dispenser", "visible": False, "observation_states": []},
    ]}
    result = infer_world_state_frame(frame, scene, [
        ("held_by", ("mug", "robot")),
        ("pressed", ("button",)),
        ("aligned", ("mug", "dispenser")),
    ])
    by_name = {item["predicate"]: item for item in result}
    assert by_name["held_by"]["truth"] == "true"
    assert by_name["held_by"]["confidence"] < .8
    assert by_name["pressed"]["truth"] == "unknown"
    assert by_name["aligned"]["truth"] == "unknown"


def test_unary_reachable_uses_robot_proximity():
    scene = {
        "concept_index": {"cup": ["cup"], "robot": ["robot"]},
        "nodes": [
            {"id": "cup", "evidence_count": 1},
            {"id": "robot", "evidence_count": 1},
        ],
    }
    observation = lambda identifier, box: {
        "id": identifier, "camera": "right", "bbox": box, "confidence": .9,
    }
    frame = {"entity_states": [
        {"id": "cup", "visible": True, "observation_states": [
            observation("cup-right", [.1, .1, .2, .2])
        ]},
        {"id": "robot", "visible": True, "observation_states": [
            observation("robot-right", [.2, .1, .3, .2])
        ]},
    ]}
    state = infer_world_state_frame(
        frame, scene, [("reachable", ("mug",))]
    )[0]
    assert state["truth"] == "true"


def test_2d_separation_does_not_claim_negative_physical_state():
    scene = {
        "concept_index": {"cup": ["cup"], "robot": ["robot"]},
        "nodes": [
            {"id": "cup", "evidence_count": 1},
            {"id": "robot", "evidence_count": 1},
        ],
    }
    frame = {"entity_states": [
        {"id": "cup", "visible": True, "observation_states": [{
            "id": "cup-eye", "camera": "eye", "bbox": [.0, .0, .1, .1],
            "confidence": .9,
        }]},
        {"id": "robot", "visible": True, "observation_states": [{
            "id": "robot-eye", "camera": "eye", "bbox": [.8, .8, .9, .9],
            "confidence": .9,
        }]},
    ]}
    states = infer_world_state_frame(frame, scene, [
        ("reachable", ("mug",)),
        ("held_by", ("mug", "robot")),
    ])
    assert all(state["truth"] == "unknown" for state in states)


def test_control_and_visual_contact_support_pressed_and_released():
    scene = {
        "concept_index": {
            "cup": ["cup"], "robot": ["robot"], "button": ["button"]
        },
        "nodes": [
            {"id": "cup", "evidence_count": 1},
            {"id": "robot", "evidence_count": 1},
            {"id": "button", "evidence_count": 1},
        ],
    }
    def observation(identifier, box):
        return {
            "id": identifier, "camera": "eye", "bbox": box, "confidence": .9
        }
    frame = {
        "control_state": {
            "gripper_phase": "opening", "arm_motion_norm": .2
        },
        "entity_states": [
            {"id": "cup", "visible": True, "observation_states": [
                observation("cup-eye", [.1, .1, .2, .2])
            ]},
            {"id": "button", "visible": True, "observation_states": [
                observation("button-eye", [.2, .1, .22, .13])
            ]},
            {"id": "robot", "visible": True, "observation_states": [
                observation("robot-eye", [.19, .1, .3, .2])
            ]},
        ],
    }
    states = infer_world_state_frame(frame, scene, [
        ("pressed", ("button",)), ("released", ("cup",))
    ])
    assert all(state["truth"] == "true" for state in states)
    assert all("control" in state["source"] for state in states)


def test_positive_vertical_alignment_is_observable():
    scene = {
        "concept_index": {"cup": ["cup"], "dispenser": ["dispenser"]},
        "nodes": [
            {"id": "cup", "evidence_count": 1},
            {"id": "dispenser", "evidence_count": 1},
        ],
    }
    frame = {"entity_states": [
        {"id": "cup", "visible": True, "observation_states": [{
            "id": "cup-eye", "camera": "eye", "bbox": [.45, .5, .55, .7],
            "confidence": .9,
        }]},
        {"id": "dispenser", "visible": True, "observation_states": [{
            "id": "dispenser-eye", "camera": "eye", "bbox": [.48, .3, .52, .4],
            "confidence": .8,
        }]},
    ]}
    result = infer_world_state_frame(
        frame, scene, [("under_dispenser", ("cup", "dispenser"))]
    )[0]
    assert result["truth"] == "true"
