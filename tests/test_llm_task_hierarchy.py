import json

import pytest

from graph_world_model.task.llm_hierarchy import (
    HierarchicalTaskGraphExtractor,
    TaskGraphValidationError,
)


def _scene():
    return {
        "nodes": [
            {"id": "entity/mug/00", "kind": "entity", "label": "mug"},
            {"id": "entity/machine/00", "kind": "entity", "label": "coffee machine"},
        ],
        "edges": [],
    }


def test_cached_llm_graph_is_validated_and_bound():
    response = json.dumps({
        "nodes": [
            {"id": "i", "kind": "instruction", "label": "brew coffee"},
            {"id": "a", "kind": "activity", "label": "brew"},
            {"id": "c", "kind": "composite", "label": "prepare"},
            {"id": "s", "kind": "atomic", "label": "move mug"},
            {"id": "p", "kind": "phase", "label": "acquire"},
            {
                "id": "x", "kind": "primitive", "label": "grasp mug",
                "skill": "grasp", "grounding": ["mug"],
                "preconditions": ["reachable(mug)"], "effects": ["held_by(mug,robot)"],
            },
        ],
        "edges": [
            {"type": "decomposes_to", "source": "i", "target": "a"},
            {"type": "decomposes_to", "source": "a", "target": "c"},
            {"type": "decomposes_to", "source": "c", "target": "s"},
            {"type": "decomposes_to", "source": "s", "target": "p"},
            {"type": "decomposes_to", "source": "p", "target": "x"},
        ],
    })
    graph = HierarchicalTaskGraphExtractor().extract("brew", _scene(), cached_response=response)
    assert graph["validation"]["valid"]
    assert graph["nodes"][-1]["grounding_ids"] == ["entity/mug/00"]


def test_rejects_hallucinated_scene_object():
    response = json.dumps({
        "nodes": [
            {"id": "i", "kind": "instruction", "label": "brew coffee"},
            {"id": "a", "kind": "activity", "label": "brew"},
            {
                "id": "x", "kind": "primitive", "label": "grasp",
                "skill": "grasp", "grounding": ["kettle"],
            },
        ],
        "edges": [
            {"type": "decomposes_to", "source": "i", "target": "a"},
            {"type": "decomposes_to", "source": "a", "target": "x"},
        ],
    })
    with pytest.raises(TaskGraphValidationError, match="kettle"):
        HierarchicalTaskGraphExtractor().extract("brew", _scene(), cached_response=response)
