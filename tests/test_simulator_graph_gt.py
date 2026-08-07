from graph_world_model.data.simulator_graph_gt import _active_primitive, _sustained_first


def test_sustained_first_rejects_single_frame_noise():
    assert _sustained_first([False, True, False, True, True, True]) == 3


def test_preparecoffee_task_boundaries_select_primitives():
    boundaries = {
        "grasp": 10,
        "near_machine": 18,
        "under_dispenser": 20,
        "release": 25,
        "machine_on": 30,
        "terminal_success": 31,
    }
    assert _active_primitive(0, boundaries).endswith("acquire_mug")
    assert _active_primitive(10, boundaries).endswith("transport_mug")
    assert _active_primitive(18, boundaries).endswith("align_release_mug")
    assert _active_primitive(25, boundaries).endswith("press_button")
