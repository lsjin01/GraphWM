import numpy as np
import pytest

from graph_world_model.perception.control_evidence import load_control_evidence


def test_control_evidence_extracts_gripper_phase(tmp_path):
    path = tmp_path / "actions.npz"
    actions = np.zeros((3, 12), dtype=np.float32)
    actions[:, -1] = [-1, 0, 1]
    np.savez(path, action=actions)
    states = load_control_evidence(3, path)
    assert [state["gripper_phase"] for state in states] == [
        "closing", "holding", "opening"
    ]


def test_control_evidence_rejects_frame_mismatch(tmp_path):
    path = tmp_path / "actions.npz"
    np.savez(path, action=np.zeros((2, 12), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match"):
        load_control_evidence(3, path)


def test_control_evidence_supports_episode_slice(tmp_path):
    path = tmp_path / "actions.npz"
    np.savez(path, action=np.arange(20, dtype=np.float32).reshape(5, 4))
    states = load_control_evidence(2, path, frame_offset=2)
    assert states[0]["action"] == [8.0, 9.0, 10.0, 11.0]
    assert states[1]["action"] == [12.0, 13.0, 14.0, 15.0]
