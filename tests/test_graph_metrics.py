from graph_world_model.perception.graph_metrics import evaluate_graph_structure


def test_graph_metrics_require_observation_not_task_hypothesis():
    scene = {
        "nodes": [
            {"id": "machine", "label": "coffee machine", "evidence_count": 1},
            {"id": "nozzle", "label": "dispenser", "evidence_count": 1},
            {"id": "button-h", "label": "button", "evidence_count": 0},
        ],
        "edges": [
            {"type": "has_part", "source": "machine", "target": "nozzle"},
            {"type": "has_part", "source": "machine", "target": "button-h"},
        ],
        "grounding_edges": [
            {
                "source": "align", "query": "dispenser", "target": "nozzle",
                "status": "observed_candidate",
            },
            {
                "source": "press", "query": "button", "target": "button-h",
                "status": "unobserved_hypothesis",
            },
        ],
    }
    annotations = {
        "required_observed_concepts": ["coffee machine", "dispenser", "button"],
        "required_parent_relations": [
            {"parent": "coffee machine", "part": "dispenser"},
            {"parent": "coffee machine", "part": "button"},
        ],
        "required_task_groundings": [
            {"task_id": "align", "concept": "dispenser"},
            {"task_id": "press", "concept": "button"},
        ],
    }
    result = evaluate_graph_structure(scene, annotations)
    assert result["category_scores"] == {
        "observed_concepts": .6667,
        "parent_relations": .5,
        "task_groundings": .5,
    }
    assert result["overall_recall"] == .5714
