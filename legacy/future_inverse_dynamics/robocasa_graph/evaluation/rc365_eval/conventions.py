"""Data conventions for RoboCasa365 closed-loop evaluation.

These constants pin down the two array layouts that silently break rollouts
when confused. Source of truth:
  robocasa/utils/lerobot_utils.py  (ACTION_KEY_ORDERING_HDF5,
                                    LEROBOT_STATE_TO_HDF5_STATE)
  robocasa/models/assets/groot_dataset_assets/PandaOmron_modality.json

DATASET action layout (12,) — what LeRobot-format policies are trained on:
    [0:4]  base_motion (x, y, yaw, torso)
    [4:5]  control_mode
    [5:8]  end_effector_position (delta)
    [8:11] end_effector_rotation (delta)
    [11:12] gripper_close

ENV action layout (12,) — what robosuite env.step() expects (HDF5 order):
    [0:3]  end_effector_position
    [3:6]  end_effector_rotation
    [6:7]  gripper_close
    [7:11] base_motion
    [11:12] control_mode

STATE (16,) — `observation.state` in the LeRobot datasets:
    [0:3]   robot0_base_pos
    [3:7]   robot0_base_quat
    [7:10]  robot0_base_to_eef_pos
    [10:14] robot0_base_to_eef_quat
    [14:16] robot0_gripper_qpos
"""
import numpy as np

CAMERAS = ["robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"]
IMG_SIZE = 256
CONTROL_FREQ = 20

STATE_KEYS = [
    ("robot0_base_pos", 3),
    ("robot0_base_quat", 4),
    ("robot0_base_to_eef_pos", 3),
    ("robot0_base_to_eef_quat", 4),
    ("robot0_gripper_qpos", 2),
]

# dataset-order index -> env-order index
_DS2ENV = np.empty(12, dtype=np.int64)
_DS2ENV[5:8] = np.arange(0, 3)     # eef pos
_DS2ENV[8:11] = np.arange(3, 6)    # eef rot
_DS2ENV[11] = 6                    # gripper
_DS2ENV[0:4] = np.arange(7, 11)    # base motion
_DS2ENV[4] = 11                    # control mode


def dataset_action_to_env(a):
    """(..., 12) dataset-order action -> env-order action."""
    a = np.asarray(a)
    out = np.zeros_like(a)
    out[..., _DS2ENV] = a
    return out


def env_action_to_dataset(a):
    a = np.asarray(a)
    return a[..., _DS2ENV]


def obs_to_state16(obs):
    """Assemble the 16-dim `observation.state` vector from a robosuite obs dict."""
    parts = []
    for key, dim in STATE_KEYS:
        v = obs.get(key)
        if v is None:
            raise KeyError(
                f"observable '{key}' missing from env obs — available keys: "
                f"{sorted(k for k in obs if not k.endswith('image'))}")
        assert len(v) == dim, (key, len(v), dim)
        parts.append(np.asarray(v, dtype=np.float32))
    return np.concatenate(parts)


def obs_images(obs, flip=True):
    """{cam: uint8 [H,W,3] RGB}. robosuite offscreen images are vertically
    flipped; flip=True restores dataset orientation."""
    out = {}
    for cam in CAMERAS:
        img = obs[f"{cam}_image"]
        out[cam] = img[::-1].copy() if flip else img
    return out
