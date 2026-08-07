import importlib.util
from pathlib import Path


def _adapter():
    path = Path(__file__).parents[1] / "scripts/data/cache_all_robocasa.py"
    spec = importlib.util.spec_from_file_location("cache_all_robocasa", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _kettle_meta():
    return {
        "lang": (
            "Pick the kettle from the counter and place it on a stove burner. "
            "Then turn the burner on."
        ),
        "object_cfgs": [
            {
                "name": "obj",
                "obj_groups": "kettle_non_electric",
                "placement": {"fixture": "counter_target"},
                "info": {
                    "cat": "kettle_non_electric",
                    "groups": ["kettle_non_electric"],
                    "groups_containing_sampled_obj": ["kettle", "cookware"],
                },
            },
            {
                "name": "stove_distr",
                "obj_groups": ["pan", "pot"],
                "placement": {"fixture": "stove_target"},
                "info": {"cat": "pan", "groups": ["pan"]},
            },
        ],
        "fixtures": {
            "stove_target": {"cls": "Stovetop"},
            "counter_target": {"cls": "Counter"},
            "counter_other_1": {"cls": "Counter"},
            "counter_other_2": {"cls": "Counter"},
        },
        "fixture_refs": {
            "stove": "stove_target",
            "counter": "counter_target",
        },
    }


def test_kettle_graph_removes_distractor_and_duplicate_counters():
    adapter = _adapter()
    meta = _kettle_meta()
    nodes = adapter.relevant_scene(meta, [meta["lang"]], max_nodes=32)
    ids = {node["id"] for node in nodes}
    labels = [node["label"] for node in nodes]

    assert "object/stove_distr" not in ids
    assert labels.count("counter") == 1
    assert "fixture/stove_target" in ids
    assert "part/stove_target/burner" in ids


def test_singular_fixture_grounding_selects_one_instance():
    adapter = _adapter()
    nodes = [
        {"id": "fixture/a", "kind": "fixture", "label": "counter",
         "aliases": ["counter"], "priority": 4},
        {"id": "fixture/b", "kind": "fixture", "label": "counter",
         "aliases": ["counter"], "priority": 1},
    ]
    grounded = adapter.grounded_nodes("pick the kettle from the counter", nodes)
    assert grounded == [0]


def test_explicit_collection_can_ground_multiple_instances():
    adapter = _adapter()
    nodes = [
        {"id": "object/a", "kind": "object", "label": "bowl",
         "aliases": ["bowl"], "priority": 3},
        {"id": "object/b", "kind": "object", "label": "bowl",
         "aliases": ["bowl"], "priority": 3},
    ]
    assert adapter.grounded_nodes("move all bowls", nodes) == [0, 1]


def test_instruction_decomposition_and_pronoun_coreference():
    adapter = _adapter()
    primitives = adapter.instruction_primitives(
        "Pick the mug from the cabinet, place it under the coffee machine "
        "dispenser, and press the start button."
    )
    assert primitives == [
        "Pick the mug from the cabinet",
        "place it under the coffee machine dispenser",
        "press the start button",
    ]
    nodes = [
        {"kind": "object", "label": "mug", "aliases": ["mug"], "priority": 3},
        {"kind": "fixture", "label": "coffee machine",
         "aliases": ["coffee machine"], "priority": 4},
    ]
    grounded = adapter.grounded_primitives(primitives, nodes)
    assert grounded[0] == [0]
    assert grounded[1] == [0, 1]
