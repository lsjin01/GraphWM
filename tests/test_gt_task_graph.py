from graph_world_model.data.gt_task_graph import build_gt_task_graph
from tests.fixtures import preparecoffee_teacher


def test_gt_task_status_and_observation_grounding():
    teacher = preparecoffee_teacher()
    scene = {
        "nodes": [
            {"id": "entity/mug", "kind": "entity", "label": "mug"},
            {"id": "entity/coffee_machine", "kind": "entity", "label": "coffee machine"},
            {"id": "part/dispenser", "kind": "part", "label": "dispenser"},
        ],
        "edges": [],
    }
    task = build_gt_task_graph(teacher, 300, scene)
    active_steps = [
        node for node in task["nodes"]
        if node["kind"] == "step" and node["status"] == "active"
    ]
    assert [node["stage"] for node in active_steps] == ["place"]
    assert task["grounding_edges"]
    assert all(
        edge["target"].startswith(("entity/", "part/"))
        for edge in task["grounding_edges"]
    )
    assert all("gt_entity_id" in edge for edge in task["grounding_edges"])
