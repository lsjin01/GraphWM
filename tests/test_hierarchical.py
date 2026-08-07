from graph_world_model.data.hierarchical import build_observed_episode_graph
from tests.fixtures import preparecoffee_teacher


def test_hierarchical_graph_separates_observation_and_teacher_contract():
    graph = build_observed_episode_graph(preparecoffee_teacher(), frame=300)
    kinds = {node["kind"] for node in graph["scene_graph"]["nodes"]}
    assert {"room", "robot", "robot_part", "fixture", "fixture_part", "object"} <= kinds
    active_steps = [
        node for node in graph["task_graph"]["nodes"]
        if node["kind"] == "step" and node["status"] == "active"
    ]
    assert [node["id"] for node in active_steps] == ["step/1:place"]
    assert "mujoco_state" in graph["observation_contract"]["teacher_only"]
