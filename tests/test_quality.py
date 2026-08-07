from graph_world_model.perception.quality import evaluate_fused_graph


def test_quality_gate_rejects_unverified_grounding():
    payload = {
        "scene_graph": {
            "nodes": [
                {"id": "cup", "kind": "entity", "label": "cup"},
                {"id": "machine", "kind": "entity", "label": "coffee machine"},
                {
                    "id": "button", "kind": "part", "label": "button",
                    "task_grounding_eligible": False,
                },
            ],
            "grounding_edges": [{
                "query": "button", "target": "button",
                "status": "observed_candidate",
            }],
        },
        "task_graph": {"nodes": [{"grounding": ["button"]}]},
        "provenance": {
            "simulator_identifiers_used_for_scene_identity": False
        },
        "frames": [],
    }
    result = evaluate_fused_graph(payload)
    assert not result["passed"]
    assert not result["gates"]["no_unverified_part_grounding"]


def test_quality_gate_rejects_unsupported_ambiguous_identity_merge():
    payload = {
        "scene_graph": {
            "nodes": [{
                "id": "entity/cup/00", "kind": "entity",
                "identity_ambiguous_concept": True,
                "identity_appearance_support": 0, "evidence_count": 2,
            }],
            "grounding_edges": [],
        },
        "task_graph": {"nodes": []},
        "provenance": {},
    }
    result = evaluate_fused_graph(payload)
    assert not result["gates"]["no_unsupported_ambiguous_identity_merge"]


def test_quality_gate_reports_observed_task_coverage():
    payload = {
        "scene_graph": {
            "nodes": [
                {"id": "cup", "kind": "entity", "label": "cup"},
                {"id": "machine", "kind": "entity", "label": "coffee machine"},
            ],
            "grounding_edges": [{
                "query": "mug", "target": "cup",
                "status": "observed_candidate", "task_relevance_score": .8,
            }],
        },
        "task_graph": {"nodes": [{"grounding": ["mug"]}]},
        "provenance": {
            "simulator_identifiers_used_for_scene_identity": False
        },
        "frames": [],
    }
    result = evaluate_fused_graph(payload)
    assert result["passed"]
    assert result["metrics"]["observed_grounding_coverage"] == 1.0
