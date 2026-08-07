import numpy as np

from graph_world_model.perception.clip_verifier import (
    semantic_decision,
    unknown_resolution,
)
from graph_world_model.perception.grounded_sam2 import (
    canonical_detection_label,
    canonical_label,
    class_aware_box_fusion,
    class_aware_nms,
    cross_model_consensus,
    detection_queries,
    detection_sanity_filter,
    discover_keyframe_tracklets,
    select_adaptive_keyframes,
    select_graph_detections,
    enforce_part_parent_hierarchy,
    mask_state,
    task_conditioned_vocabulary,
    temporal_label_consensus,
)


def test_adaptive_keyframes_add_brief_visual_change():
    frames = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(20)]
    frames[11] = np.full((16, 16, 3), 255, dtype=np.uint8)
    selected = select_adaptive_keyframes(
        frames, stride=10, anchor_frame=5, max_motion_frames=1
    )
    assert {0, 5, 10, 19}.issubset(selected)
    assert 11 in selected


def test_graph_detection_limit_preserves_label_diversity_and_parts():
    detections = [
        {"label": "cup", "score": .9 - index * .01, "id": index}
        for index in range(5)
    ] + [
        {"label": "coffee machine", "score": .5, "id": 5},
        {"label": "dispenser", "score": .3, "id": 6},
    ]
    selected = select_graph_detections(detections, maximum=3)
    assert {item["label"] for item in selected} == {
        "cup", "coffee machine", "dispenser"
    }


def test_vocabulary_uses_task_and_instruction_without_sim_ids():
    graph = {"nodes": [{"grounding": ["mug", "coffee machine"]}]}
    result = task_conditioned_vocabulary("Take the mug from the cabinet", graph)
    assert "cup" in result
    assert "cabinet" in result
    assert "robot gripper" in result


def test_composite_grounding_label_is_canonicalized():
    assert canonical_label(
        "robot arm robot gripper", ["robot arm", "robot gripper"]
    ) == "robot gripper"
    assert canonical_label("coffee machiner", ["coffee machine"]) == "coffee machine"


def test_descriptive_queries_map_back_to_stable_graph_labels():
    queries, mapping = detection_queries(["cup", "coffee machine", "dispenser"])
    assert "drinking mug with a handle" in queries
    assert "countertop espresso coffee maker appliance" in queries
    assert mapping["coffee dispensing nozzle"] == "dispenser"
    label, matched = canonical_detection_label(
        "countertop espresso coffee maker appliance", queries, mapping
    )
    assert label == "coffee machine"
    assert matched == "countertop espresso coffee maker appliance"
    label, matched = canonical_detection_label(
        "coffee nozzle coffee spout", queries, mapping
    )
    assert label == "dispenser"
    assert matched in {
        "coffee dispensing nozzle",
        "coffee outlet spout",
        "small coffee pouring nozzle",
    }
    assert canonical_detection_label("coffee", queries, mapping)[0] == "unknown"


def test_nms_is_class_aware():
    items = [
        {"label": "cup", "score": .9, "bbox_px": [0, 0, 10, 10]},
        {"label": "cup", "score": .8, "bbox_px": [1, 1, 10, 10]},
        {"label": "button", "score": .7, "bbox_px": [1, 1, 10, 10]},
    ]
    assert len(class_aware_nms(items, .5)) == 2


def test_box_fusion_combines_paraphrase_boxes_by_graph_label():
    items = [
        {
            "label": "cup", "matched_query": "cup", "score": .8,
            "bbox_px": [0, 0, 10, 10],
        },
        {
            "label": "cup", "matched_query": "ceramic coffee cup", "score": .6,
            "bbox_px": [1, 1, 11, 11],
        },
        {
            "label": "button", "matched_query": "button", "score": .5,
            "bbox_px": [1, 1, 11, 11],
        },
    ]
    result = class_aware_box_fusion(items, .4)
    assert [item["label"] for item in result] == ["cup", "button"]
    assert result[0]["fusion_count"] == 2
    assert set(result[0]["fused_queries"]) == {"cup", "ceramic coffee cup"}


def test_semantic_verifier_decision_is_conservative():
    assert semantic_decision(
        "cup", {"cup": .7, "jar": .2, "other": .1}
    ) == "verified"
    assert semantic_decision(
        "cup", {"cup": .08, "jar": .75, "other": .17}
    ) == "rejected"
    assert semantic_decision(
        "coffee machine", {"coffee machine": .3, "toaster": .5, "other": .2}
    ) == "uncertain"
    assert unknown_resolution({"cup": .7, "coffee machine": .2, "other": .1}) == "cup"
    assert unknown_resolution({"cup": .48, "coffee machine": .35, "other": .17}) is None


def test_mask_state_returns_normalized_box():
    mask = np.full((10, 20), -2.0)
    mask[2:6, 4:12] = 2.0
    state = mask_state(mask, 20, 10)
    assert state["bbox"] == [.2, .2, .6, .6]
    assert state["visible"]


def test_sanity_filter_rejects_large_affordance_and_duplicate_semantics():
    items = [
        {"label": "robot arm", "score": .8, "bbox_px": [100, 100, 250, 250]},
        {"label": "sink", "score": .4, "bbox_px": [101, 101, 249, 249]},
        {"label": "button", "score": .7, "bbox_px": [0, 0, 100, 100]},
        {"label": "button", "score": .6, "bbox_px": [20, 20, 30, 30]},
    ]
    result = detection_sanity_filter(items, 256, 256)
    assert [item["label"] for item in result] == ["robot arm", "button"]
    assert result[1]["bbox_px"] == [20, 20, 30, 30]


def test_temporal_consensus_rejects_one_frame_label():
    anchor = [
        {"label": "cup", "score": .8, "bbox_px": [0, 0, 10, 10]},
        {"label": "sink", "score": .4, "bbox_px": [0, 0, 20, 20]},
    ]
    keyframes = [
        anchor,
        [{"label": "cup", "score": .7, "bbox_px": [2, 0, 12, 10]}],
    ]
    promoted, rejected = temporal_label_consensus(anchor, keyframes, 2)
    assert [item["label"] for item in promoted] == ["cup"]
    assert [item["label"] for item in rejected] == ["sink"]


def test_keyframe_discovery_finds_object_absent_from_preferred_anchor():
    keyframes = [
        (0, [{"label": "sink", "score": .5, "bbox_px": [0, 0, 20, 20]}]),
        (10, [{"label": "cup", "score": .7, "bbox_px": [50, 50, 70, 70]}]),
        (20, [{"label": "cup", "score": .9, "bbox_px": [51, 50, 71, 70]}]),
    ]
    promoted, rejected = discover_keyframe_tracklets(keyframes, minimum_support=2)
    assert [item["label"] for item in promoted] == ["cup"]
    assert promoted[0]["anchor_frame"] == 20
    assert promoted[0]["observed_keyframes"] == [10, 20]
    assert [item["label"] for item in rejected] == ["sink"]


def test_keyframe_discovery_keeps_two_instances_of_same_class():
    keyframes = [
        (0, [
            {"label": "cup", "score": .8, "bbox_px": [0, 0, 10, 10]},
            {"label": "cup", "score": .7, "bbox_px": [80, 0, 90, 10]},
        ]),
        (10, [
            {"label": "cup", "score": .9, "bbox_px": [1, 0, 11, 10]},
            {"label": "cup", "score": .6, "bbox_px": [79, 0, 89, 10]},
        ]),
    ]
    promoted, _ = discover_keyframe_tracklets(keyframes, minimum_support=2)
    assert len(promoted) == 2
    assert {item["anchor_frame"] for item in promoted} == {0, 10}


def test_verified_single_keyframe_object_is_retained():
    keyframes = [(10, [{
        "label": "cup", "score": .7, "bbox_px": [5, 5, 20, 20],
        "semantic_status": "verified", "task_grounding_eligible": True,
    }])]
    promoted, rejected = discover_keyframe_tracklets(keyframes, minimum_support=2)
    assert len(promoted) == 1
    assert not rejected


def test_clip_verified_single_keyframe_entity_is_retained():
    promoted, rejected = discover_keyframe_tracklets([(10, [{
        "label": "cabinet",
        "score": .42,
        "bbox_px": [5, 5, 80, 100],
        "semantic_status": "clip_verified",
        "task_grounding_eligible": True,
    }])])
    assert len(promoted) == 1
    assert promoted[0]["label"] == "cabinet"
    assert not rejected


def test_cross_model_consensus_requires_spatial_semantic_agreement():
    first = [
        {"label": "robot gripper", "score": .7, "bbox_px": [0, 0, 20, 20]},
        {"label": "sink", "score": .5, "bbox_px": [20, 20, 40, 40]},
        {"label": "cabinet", "score": .45, "bbox_px": [0, 0, 50, 50]},
    ]
    second = [
        {"label": "robot arm", "score": .8, "bbox_px": [1, 1, 21, 21]},
        {"label": "sink", "score": .6, "bbox_px": [100, 100, 120, 120]},
    ]
    promoted, rejected = cross_model_consensus(first, second)
    assert [item["label"] for item in promoted] == ["robot arm", "cabinet"]
    assert [item["label"] for item in rejected] == ["sink"]


def test_weak_verified_part_survives_ensemble_for_temporal_confirmation():
    part = {
        "label": "dispenser",
        "score": .21,
        "bbox_px": [20, 20, 30, 35],
        "semantic_status": "verified_part",
        "task_grounding_eligible": True,
    }
    promoted, rejected = cross_model_consensus([part], [])
    assert not rejected
    assert promoted[0]["requires_temporal_confirmation"]
    assert promoted[0]["ensemble_support"] == 1


def test_weak_part_requires_two_keyframes_despite_semantic_verification():
    part = {
        "label": "dispenser",
        "score": .21,
        "bbox_px": [20, 20, 30, 35],
        "semantic_status": "verified_part",
        "task_grounding_eligible": True,
        "requires_temporal_confirmation": True,
    }
    promoted, rejected = discover_keyframe_tracklets([(0, [part])], minimum_support=2)
    assert not promoted
    assert len(rejected) == 1
    promoted, rejected = discover_keyframe_tracklets(
        [(0, [part]), (10, [{**part, "bbox_px": [21, 20, 31, 35]}])],
        minimum_support=2,
    )
    assert len(promoted) == 1
    assert not rejected


def test_temporally_repeated_uncertain_clip_part_is_promoted():
    part = {
        "label": "dispenser",
        "score": .24,
        "bbox_px": [20, 20, 30, 35],
        "semantic_status": "clip_uncertain",
        "task_grounding_eligible": False,
        "part_candidate_eligible": True,
        "requires_temporal_confirmation": True,
        "semantic_verifier_scores": {"dispenser": .27, "robot": .35},
    }
    promoted, rejected = discover_keyframe_tracklets([
        (0, [part]),
        (10, [{
            **part,
            "bbox_px": [21, 20, 31, 35],
            "semantic_verifier_scores": {"dispenser": .20, "robot": .42},
        }]),
    ])
    assert not rejected
    assert promoted[0]["task_grounding_eligible"]
    assert promoted[0]["semantic_status"] == "verified_part_temporal_clip"
    assert promoted[0]["temporal_clip_support"] == 2


def test_clip_rejected_part_is_not_temporally_promoted():
    part = {
        "label": "dispenser",
        "score": .3,
        "bbox_px": [20, 20, 30, 35],
        "semantic_status": "clip_rejected",
        "task_grounding_eligible": False,
        "part_candidate_eligible": False,
        "semantic_verifier_scores": {"dispenser": .05, "gauge": .8},
    }
    ensemble, rejected = cross_model_consensus([part], [])
    assert not ensemble
    assert rejected == [part]


def test_part_tracklet_uses_parent_normalized_coordinates():
    base = {
        "label": "dispenser",
        "score": .25,
        "semantic_status": "clip_uncertain",
        "task_grounding_eligible": False,
        "part_candidate_eligible": True,
        "requires_temporal_confirmation": True,
        "semantic_verifier_scores": {"dispenser": .25, "robot": .3},
    }
    promoted, rejected = discover_keyframe_tracklets([
        (0, [{
            **base,
            "bbox_px": [20, 20, 40, 40],
            "bbox_parent_norm": [.2, .2, .4, .4],
        }]),
        (10, [{
            **base,
            "bbox_px": [120, 120, 160, 160],
            "bbox_parent_norm": [.21, .2, .41, .4],
        }]),
    ])
    assert not rejected
    assert promoted[0]["keyframe_support"] == 2


def test_persistent_robot_occluded_dispenser_is_localized_as_affordance():
    part = {
        "label": "dispenser",
        "score": .31,
        "bbox_px": [180, 50, 250, 125],
        "bbox_parent_norm": [.7, .3, .98, .75],
        "semantic_status": "clip_rejected",
        "task_grounding_eligible": False,
        "part_candidate_eligible": True,
        "part_candidate_reason": "possible_robot_occlusion",
        "requires_temporal_confirmation": True,
        "semantic_verifier_scores": {"dispenser": .04, "robot": .7},
    }
    promoted, rejected = discover_keyframe_tracklets([
        (300, [part]),
        (450, [{
            **part,
            "score": .29,
            "bbox_px": [175, 48, 252, 127],
            "bbox_parent_norm": [.68, .29, .99, .76],
        }]),
    ])
    assert not rejected
    assert promoted[0]["task_grounding_eligible"]
    assert (
        promoted[0]["semantic_status"]
        == "localized_part_temporal_robot_occlusion"
    )
    assert promoted[0]["temporal_occlusion_support"] == 2


def test_orphan_dispenser_remains_unassigned_not_parent_proxy():
    result = enforce_part_parent_hierarchy([
        {"label": "dispenser", "score": .7, "bbox_px": [20, 20, 90, 110]},
        {"label": "button", "score": .5, "bbox_px": [40, 30, 48, 38]},
    ])
    assert [item["label"] for item in result] == ["dispenser", "button"]
    assert result[0]["semantic_status"] == "unassigned_orphan_part"
    assert not result[0]["task_grounding_eligible"]
    assert not result[1]["task_grounding_eligible"]


def test_orphan_part_is_retained_but_not_groundable_when_parent_is_elsewhere():
    result = enforce_part_parent_hierarchy([
        {"label": "coffee machine", "score": .8, "bbox_px": [0, 0, 80, 100]},
        {"label": "dispenser", "score": .7, "bbox_px": [150, 150, 210, 230]},
    ])
    assert [item["label"] for item in result] == ["coffee machine", "dispenser"]
    assert not result[1]["task_grounding_eligible"]


def test_explicitly_rejected_part_is_not_promoted_by_parent_containment():
    result = enforce_part_parent_hierarchy([
        {"label": "coffee machine", "score": .8, "bbox_px": [0, 0, 100, 100]},
        {
            "label": "dispenser",
            "score": .3,
            "bbox_px": [20, 20, 40, 40],
            "semantic_status": "clip_rejected",
            "task_grounding_eligible": False,
        },
    ])
    part = next(item for item in result if item["label"] == "dispenser")
    assert part["semantic_status"] == "clip_rejected"
    assert not part["task_grounding_eligible"]
