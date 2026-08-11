"""Environment creation and single-episode rollout for RoboCasa365."""
import json
import os
import time

import imageio
import numpy as np

from .conventions import (CAMERAS, IMG_SIZE, dataset_action_to_env,
                          obs_images, obs_to_state16)
from .policy_api import EvalObs, EpisodeMeta

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def make_env(task: str, seed: int = 0, split: str = "target"):
    from robocasa.utils.env_utils import create_env
    return create_env(env_name=task, split=split, seed=seed,
                      camera_widths=IMG_SIZE, camera_heights=IMG_SIZE)


def task_horizon(task: str) -> int:
    from robocasa.utils.dataset_registry_utils import get_ds_meta
    m = get_ds_meta(task=task, source="human", split="target")
    return int(m["horizon"]) if m and m.get("horizon") else 1500


def get_instruction(env) -> str:
    try:
        ep_meta = env.get_ep_meta()
        return ep_meta.get("lang", "")
    except Exception:
        return ""


def run_episode(env, policy, task: str, seed: int, horizon: int,
                video_path: str | None = None, video_skip: int = 4):
    """Roll one episode. Returns dict(success, steps, seconds, instruction)."""
    obs = env.reset()
    instruction = get_instruction(env)
    meta = EpisodeMeta(task=task, instruction=instruction, seed=seed, horizon=horizon)
    policy.reset(meta)

    writer = None
    if video_path:
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        writer = imageio.get_writer(video_path, fps=20 // video_skip, codec="libx264",
                                    output_params=["-pix_fmt", "yuv420p"])
    success = False
    t0 = time.time()
    t = 0
    for t in range(horizon):
        eobs = EvalObs(t=t, images=obs_images(obs), state=obs_to_state16(obs),
                       instruction=instruction)
        a_ds = np.asarray(policy.act(eobs), dtype=np.float64).reshape(12)
        obs, _, _, _ = env.step(dataset_action_to_env(a_ds))
        if writer and t % video_skip == 0:
            frame = np.concatenate([eobs.images[c] for c in CAMERAS], axis=1)
            writer.append_data(frame)
        if env._check_success():
            success = True
            break
    if writer:
        writer.close()
    return dict(success=bool(success), steps=int(t + 1),
                seconds=round(time.time() - t0, 1), instruction=instruction)
