from graph_world_model.perception.quality import evaluate_fused_graph


def payload_with_relation(relation):
    return {
        "scene_graph": {
            "nodes": [
                {"id": "entity/a/00", "kind": "entity"},
                {"id": "entity/b/00", "kind": "entity"},
            ],
            "grounding_edges": [],
        },
        "task_graph": {"nodes": []},
        "frames": [{"relation_candidates": [], "relations": [relation]}],
    }


def test_quality_gate_accepts_consensus_verified_relation():
    result = evaluate_fused_graph(payload_with_relation({
        "source": "entity/a/00",
        "type": "left_of_2d",
        "target": "entity/b/00",
        "verified": True,
        "verification_source": "temporal_single_view",
    }))
    assert result["gates"]["no_unsupported_verified_relation"]


def test_quality_gate_rejects_relation_without_consensus_evidence():
    result = evaluate_fused_graph(payload_with_relation({
        "source": "entity/a/00",
        "type": "left_of_2d",
        "target": "entity/b/00",
    }))
    assert not result["gates"]["no_unsupported_verified_relation"]
