from graph_world_model.perception.relation_fusion import RelationConsensusTracker


KEY = ("entity/cup/00", "left_of_2d", "entity/machine/00")


def test_single_frame_single_camera_relation_remains_candidate():
    tracker = RelationConsensusTracker()
    candidates, verified = tracker.update({KEY: {"eye"}})
    assert len(candidates) == 1
    assert candidates[0]["verified"] is False
    assert verified == []


def test_persistent_single_camera_relation_is_promoted_on_third_frame():
    tracker = RelationConsensusTracker()
    tracker.update({KEY: {"eye"}})
    tracker.update({KEY: {"eye"}})
    _, verified = tracker.update({KEY: {"eye"}})
    assert verified[0]["verification_source"] == "temporal_single_view"
    assert verified[0]["temporal_support"] == 3


def test_two_camera_relation_is_promoted_immediately():
    tracker = RelationConsensusTracker()
    _, verified = tracker.update({KEY: {"eye", "right"}})
    assert verified[0]["verification_source"] == "multi_view"
    assert verified[0]["camera_support_count"] == 2


def test_verified_relation_has_one_frame_removal_hysteresis():
    tracker = RelationConsensusTracker()
    tracker.update({KEY: {"eye", "right"}})
    _, held = tracker.update({})
    _, removed = tracker.update({})
    assert held[0]["stale_frames"] == 1
    assert removed == []


def test_verified_relation_persists_while_endpoint_is_unobserved():
    tracker = RelationConsensusTracker()
    tracker.update({KEY: {"eye", "right"}}, visible_entities=set(KEY[::2]))
    for _ in range(10):
        _, held = tracker.update({}, visible_entities={"entity/machine/00"})
    assert len(held) == 1
    assert held[0]["observation_status"] == "occluded_memory"
    assert held[0]["unobserved_frames"] == 10
    assert held[0]["stale_frames"] == 0
