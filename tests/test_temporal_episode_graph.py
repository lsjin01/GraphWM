from graph_world_model.perception.temporal import build_timeline


def test_timeline_records_relation_deltas():
    teacher = {
        "episode": 0, "lang": "test",
        "events": [
            {"t": 0, "relations": [["in", "obj", "cab_1_left_group"]]},
            {"t": 10, "relations": [["held_by", "obj", "robot"]]},
        ],
    }
    timeline = build_timeline(teacher)
    second = timeline["snapshots"][1]
    assert ["held_by", "entity/cup/00", "entity/robot/00"] in second["delta"]["added"]
    assert ["in", "entity/cup/00", "entity/cabinet/00"] in second["delta"]["removed"]
