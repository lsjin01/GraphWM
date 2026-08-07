from graph_world_model.perception.entity_fusion import (
    build_fused_scene,
    cluster_cross_camera,
)


def node(identifier, label, camera, score=.8, **extra):
    return {
        "id": identifier, "label": label, "camera": camera,
        "detector_score": score, **extra,
    }


def test_cross_camera_merge_preserves_same_view_instances():
    clusters = cluster_cross_camera([
        node("left-cup", "cup", "left"),
        node("right-cup", "mug", "right"),
        node("right-cup-2", "cup", "right"),
    ])
    # Multiple right-view cups make identity ambiguous; without appearance
    # evidence the safe result is to preserve all three hypotheses.
    assert sorted(len(cluster) for cluster in clusters) == [1, 1, 1]
    assert all(len({item["camera"] for item in cluster}) == len(cluster) for cluster in clusters)


def test_cross_camera_ambiguous_instances_require_appearance_match():
    clusters = cluster_cross_camera([
        node("left-red", "cup", "left", appearance_embedding=[1.0, 0.0]),
        node("right-blue", "cup", "right", appearance_embedding=[0.0, 1.0]),
        node("right-red", "cup", "right", appearance_embedding=[.99, .01]),
    ])
    identifiers = [{item["id"] for item in cluster} for cluster in clusters]
    assert {"left-red", "right-red"} in identifiers
    assert {"right-blue"} in identifiers


def test_cross_camera_single_instance_per_view_has_semantic_fallback():
    clusters = cluster_cross_camera([
        node("left-machine", "coffee machine", "left"),
        node("right-machine", "coffee machine", "right"),
    ])
    assert len(clusters) == 1


def test_fusion_keeps_button_candidates_and_hypothesizes_dispenser():
    observations = [
        node("right-machine", "coffee machine", "right"),
        node("eye-machine", "coffee machine", "eye"),
        node("eye-button-1", "button", "eye"),
        node("eye-button-2", "button", "eye"),
    ]
    cache = {
        "graph": {
            "persistent_nodes": observations,
            "frames": [{
                "frame": 0, "time_sec": 0.0,
                "node_states": [
                    {"id": item["id"], "visible": True, "confidence": .9}
                    for item in observations
                ],
                "edges": [],
            }],
        },
    }
    task = {"nodes": [{
        "id": "press", "grounding": ["button", "dispenser"]
    }]}
    fused = build_fused_scene(cache, task)
    buttons = fused["concept_index"]["button"]
    assert len(buttons) == 2
    assert len(fused["concept_index"]["dispenser"]) == 1
    assert any(
        edge["query"] == "dispenser" and edge["status"] == "unobserved_hypothesis"
        for edge in fused["grounding_edges"]
    )


def test_unverified_part_is_visible_but_cannot_ground_task():
    observations = [
        node("machine", "coffee machine", "right"),
        node(
            "button-outside", "button", "eye",
            task_grounding_eligible=False,
            semantic_status="unverified_part_outside_parent",
        ),
    ]
    cache = {"graph": {
        "persistent_nodes": observations,
        "frames": [{
            "frame": 0, "time_sec": 0.0,
            "node_states": [
                {"id": item["id"], "visible": True, "confidence": .8}
                for item in observations
            ],
            "edges": [],
        }],
    }}
    fused = build_fused_scene(
        cache, {"nodes": [{"id": "press", "grounding": ["button"]}]}
    )
    grounded = [
        edge for edge in fused["grounding_edges"] if edge["query"] == "button"
    ]
    assert len(grounded) == 1
    assert grounded[0]["status"] == "unobserved_hypothesis"


def test_orphan_part_evidence_is_preserved_without_false_parent():
    observations = [
        node(
            "orphan-dispenser", "dispenser", "eye",
            task_grounding_eligible=False,
            semantic_status="unassigned_orphan_part",
        ),
    ]
    cache = {"graph": {
        "persistent_nodes": observations,
        "frames": [{
            "frame": 0, "time_sec": 0.0,
            "node_states": [{
                "id": "orphan-dispenser", "visible": True, "confidence": .7
            }],
            "edges": [],
        }],
    }}
    task = {"nodes": [{
        "id": "place", "grounding": ["coffee machine", "dispenser"]
    }]}
    fused = build_fused_scene(cache, task)
    orphan = next(
        item for item in fused["nodes"]
        if item.get("association_source") == "orphan_part_without_observed_parent"
    )
    assert not orphan["task_grounding_eligible"]
    machine = next(
        item for item in fused["nodes"]
        if item["id"] == "entity/coffee_machine/hypothesis"
    )
    assert machine["observed"] is False
    grounded_dispenser = [
        edge for edge in fused["grounding_edges"]
        if edge["query"] == "dispenser"
    ]
    assert len(grounded_dispenser) == 1
    assert grounded_dispenser[0]["status"] == "unobserved_hypothesis"


def test_part_attaches_to_its_detected_parent_when_multiple_machines_exist():
    observations = [
        node(
            "left-machine", "coffee machine", "eye",
            anchor_bbox_px=[0, 0, 80, 100],
            appearance_embedding=[1.0, 0.0],
        ),
        node(
            "right-machine", "coffee machine", "eye",
            anchor_bbox_px=[120, 0, 220, 100],
            appearance_embedding=[0.0, 1.0],
        ),
        node(
            "right-dispenser", "dispenser", "eye",
            anchor_bbox_px=[160, 40, 180, 70],
            parent_anchor_bbox_px=[120, 0, 220, 100],
            task_grounding_eligible=True,
            semantic_status="verified_part_temporal_clip",
            temporal_clip_support=2,
        ),
    ]
    cache = {"graph": {
        "persistent_nodes": observations,
        "frames": [{
            "frame": 0,
            "time_sec": 0.0,
            "node_states": [],
            "edges": [],
        }],
    }}
    fused = build_fused_scene(
        cache, {"nodes": [{"id": "place", "grounding": ["dispenser"]}]}
    )
    dispenser = next(
        item for item in fused["nodes"]
        if item["kind"] == "part" and item["label"] == "dispenser"
    )
    parent_edge = next(
        edge for edge in fused["edges"]
        if edge["type"] == "has_part" and edge["target"] == dispenser["id"]
    )
    right_observation_edge = next(
        edge for edge in fused["edges"]
        if edge["type"] == "evidence_from"
        and edge["target"] == "right-machine"
    )
    assert parent_edge["source"] == right_observation_edge["source"]
    grounding = next(
        edge for edge in fused["grounding_edges"]
        if edge["query"] == "dispenser"
    )
    assert grounding["target"] == dispenser["id"]
    assert grounding["status"] == "observed_candidate"


def test_same_parent_dispenser_tracklets_are_one_affordance_node():
    observations = [
        node(
            "machine", "coffee machine", "eye",
            anchor_bbox_px=[0, 0, 200, 200],
        ),
        node(
            "wide-dispenser", "dispenser", "eye", score=.31,
            parent_anchor_bbox_px=[0, 0, 200, 200],
            task_grounding_eligible=True,
        ),
        node(
            "small-dispenser", "dispenser", "eye", score=.26,
            parent_anchor_bbox_px=[0, 0, 200, 200],
            task_grounding_eligible=True,
        ),
    ]
    cache = {"graph": {
        "persistent_nodes": observations,
        "frames": [{"frame": 0, "time_sec": 0.0, "node_states": [], "edges": []}],
    }}
    fused = build_fused_scene(
        cache, {"nodes": [{"id": "align", "grounding": ["dispenser"]}]}
    )
    dispensers = [
        item for item in fused["nodes"]
        if item["kind"] == "part" and item["label"] == "dispenser"
    ]
    assert len(dispensers) == 1
    assert dispensers[0]["evidence_count"] == 2
    assert dispensers[0]["singleton_part_evidence_fused"]
    evidence = [
        edge["target"] for edge in fused["edges"]
        if edge["type"] == "evidence_from"
        and edge["source"] == dispensers[0]["id"]
    ]
    assert set(evidence) == {"wide-dispenser", "small-dispenser"}
