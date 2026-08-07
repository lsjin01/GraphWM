from graph_world_model.perception.open_vocab import (
    Detection,
    build_open_vocab_graph,
    build_query_vocabulary,
    select_task_conditioned_subgraph,
)


def test_instruction_extends_generic_vocabulary():
    vocabulary = build_query_vocabulary("Put the red mug under the coffee dispenser.")
    assert "mug" in vocabulary
    assert "coffee machine" in vocabulary
    assert "dispenser" in vocabulary
    assert "fixture" not in vocabulary


def test_graph_uses_observations_and_soft_cross_view_association():
    detections = [
        Detection("left", "red mug", (0.1, 0.2, 0.3, 0.5), 0.8),
        Detection("right", "red mug", (0.5, 0.2, 0.7, 0.5), 0.7),
        Detection("left", "cabinet", (0.0, 0.0, 0.8, 0.8), 0.9),
    ]
    graph = build_open_vocab_graph(detections, "Pick the red mug from the cabinet.")
    assert graph["format_version"] == 3
    assert graph["observation_contract"]["forbidden_inputs"] == [
        "fixture_class", "mujoco_id", "ground_truth_object_id"
    ]
    types = [edge["type"] for edge in graph["scene_graph"]["edges"]]
    assert "same_entity_candidate" in types
    assert "inside_2d" in types
    assert graph["grounding_edges"]


def test_exact_detector_repetitions_are_collapsed():
    item = Detection("left", "coffee machine", (0.1, 0.1, 0.5, 0.7))
    graph = build_open_vocab_graph([item, item], "Use the coffee machine.")
    observations = [
        node for node in graph["scene_graph"]["nodes"] if node["kind"] == "observation"
    ]
    assert len(observations) == 1


def test_detection_rejects_pixel_coordinates():
    try:
        Detection.from_dict({"camera": "left", "label": "mug", "bbox": [2, 3, 20, 30]})
    except ValueError as error:
        assert "[0, 1]" in str(error)
    else:
        raise AssertionError("pixel coordinates must be normalized before graph construction")


def test_instruction_selector_keeps_targets_robot_and_provenance_not_distractor():
    detections = [
        Detection("left", "red cup", (0.1, 0.2, 0.3, 0.5)),
        Detection("left", "coffee machine", (0.4, 0.1, 0.8, 0.7)),
        Detection("left", "gripper", (0.0, 0.6, 0.2, 0.9)),
        Detection("left", "sink", (0.8, 0.1, 1.0, 0.4)),
    ]
    full = build_open_vocab_graph(
        detections, "Place the mug under the coffee machine."
    )
    active = select_task_conditioned_subgraph(full)
    labels = {node.get("label") for node in active["scene_graph"]["nodes"]}
    assert {"red cup", "coffee machine", "gripper", "left"} <= labels
    assert "sink" not in labels
    assert active["selection"]["selected_from"] == 4
