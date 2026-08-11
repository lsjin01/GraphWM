#!/usr/bin/env python3
"""Paired closed-loop evaluation on newly generated PrepareCoffee environments."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
ROBOCASA_ROOT = Path(os.environ.get("ROBOCASA_ROOT", PROJECT.parent / "robocasa365/code/robocasa"))
ROBOSUITE_ROOT = Path(os.environ.get("ROBOSUITE_ROOT", PROJECT.parent / "robocasa365/code/robosuite"))
DP_ROOT = Path(os.environ.get("DIFFUSION_POLICY_ROOT", PROJECT / "third_party/diffusion_policy"))
sys.path[:0] = [str(PROJECT / "src"), str(ROBOCASA_ROOT), str(ROBOSUITE_ROOT), str(DP_ROOT)]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from scripts.eval.test_graph_vla_utility import EDGES, GRAPH_DIM, PREDICATES, TASKS, Policy


CAMERAS = [
    "robot0_agentview_left",
    "robot0_eye_in_hand",
    "robot0_agentview_right",
]


def contact(env, left: str, right: str) -> bool:
    for index in range(env.sim.data.ncon):
        item = env.sim.data.contact[index]
        a = (env.sim.model.geom_id2name(item.geom1) or "").lower()
        b = (env.sim.model.geom_id2name(item.geom2) or "").lower()
        if (left in a and right in b) or (right in a and left in b):
            return True
    return False


def body_pose(env, root_body: str) -> tuple[list[float], list[float]]:
    body_id = env.sim.model.body_name2id(root_body)
    return (
        env.sim.data.body_xpos[body_id].astype(float).tolist(),
        env.sim.data.body_xquat[body_id].astype(float).tolist(),
    )


def fixture_value(value):
    """RoboCasa versions may store fixture refs as fixture or (fixture, metadata)."""
    return value[0] if isinstance(value, tuple) else value


def online_graph(env) -> tuple[np.ndarray, dict]:
    mug_pos, mug_quat = body_pose(env, env.objects["obj"].root_body)
    distractor_pos, distractor_quat = body_pose(env, env.objects["distr_cab"].root_body)
    cabinet = fixture_value(env.fixture_refs.get("cab"))
    machine = fixture_value(env.fixture_refs.get("coffee_machine", env.coffee_machine))
    cabinet_pos, _ = body_pose(env, cabinet.root_body)
    machine_pos, _ = body_pose(env, machine.root_body)
    holding = contact(env, "gripper", "obj")
    under = bool(machine.check_receptacle_placement_for_pouring(env, "obj"))
    machine_on = bool(machine._turned_on)
    button_far = bool(machine.gripper_button_far(env))
    success = bool(env._check_success())
    near = np.linalg.norm(np.asarray(mug_pos) - np.asarray(machine_pos)) < 0.28
    if success:
        active = None
    elif under:
        active = TASKS[3]
    elif holding and near:
        active = TASKS[2]
    elif holding:
        active = TASKS[1]
    else:
        active = TASKS[0]

    task = np.zeros(5, np.float32)
    task[TASKS.index(active) if active in TASKS else 4] = 1
    predicate_values = {
        "success": success,
        "mug_under_dispenser": under,
        "machine_on": machine_on,
        "gripper_button_far": button_far,
    }
    predicates = np.asarray([float(predicate_values[k]) for k in PREDICATES], np.float32)
    dynamic = set()
    if holding:
        dynamic.add(("entity/robot", "entity/mug", "holds"))
    if under:
        dynamic.add(("fixture/coffee_machine", "entity/mug", "temporally_contains"))
        dynamic.add(("part/coffee_machine/dispenser", "entity/mug", "aligned_under"))
    elif not holding:
        dynamic.add(("fixture/cabinet", "entity/mug", "temporally_contains"))
    dynamic.add(("fixture/cabinet", "entity/distractor", "temporally_contains"))
    edges = np.asarray([float(edge in dynamic) for edge in EDGES], np.float32)
    vector = np.concatenate(
        [
            task,
            predicates,
            edges,
            np.asarray(mug_pos + mug_quat, np.float32),
            np.asarray(distractor_pos + distractor_quat, np.float32),
            np.asarray(mug_pos, np.float32) - np.asarray(cabinet_pos, np.float32),
            np.asarray(mug_pos, np.float32) - np.asarray(machine_pos, np.float32),
        ]
    )
    assert vector.shape == (GRAPH_DIM,)
    return vector, {
        "grasp": holding,
        "place": under,
        "button": machine_on,
        "success": success,
        "active_task": active,
    }


class ClosedLoopPolicy:
    def __init__(self, checkpoint: Path, device: str):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.condition = saved["condition"]
        self.model = Policy(
            saved["obs_dim"], saved["graph_dim"], saved["chunk"] * 12, saved["width"]
        )
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval().to(device)
        self.device = torch.device(device)
        self.chunk_size = saved["chunk"]
        for key in [
            "obs_mean",
            "obs_std",
            "graph_mean",
            "graph_std",
            "action_mean",
            "action_std",
        ]:
            setattr(self, key, np.asarray(saved[key]))
        repo = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
        self.vision = torch.hub.load(str(repo), "dinov2_vits14", source="local")
        self.vision.eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.chunk = None
        self.pointer = 0

    def reset(self) -> None:
        self.chunk = None
        self.pointer = 0

    @torch.no_grad()
    def plan(self, obs: dict, state: np.ndarray, graph: np.ndarray) -> np.ndarray:
        images = np.stack([obs[f"{camera}_image"][::-1].copy() for camera in CAMERAS])
        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, 224, mode="bilinear", align_corners=False)
        visual = self.vision((x - self.mean) / self.std).float().cpu().numpy().reshape(-1)
        observation = np.concatenate([visual, state]).astype(np.float32)
        observation = (observation - self.obs_mean) / self.obs_std
        if self.condition == "rgb":
            graph_input = np.zeros(GRAPH_DIM, np.float32)
        else:
            graph_input = ((graph - self.graph_mean) / self.graph_std).astype(np.float32)
        prediction = self.model(
            torch.from_numpy(observation[None]).to(self.device),
            torch.from_numpy(graph_input[None]).to(self.device),
        ).cpu().numpy()[0]
        prediction = prediction * self.action_std + self.action_mean
        return prediction.reshape(self.chunk_size, 12)

    def act(self, obs: dict, state: np.ndarray, graph: np.ndarray) -> np.ndarray:
        if self.chunk is None or self.pointer >= 5:
            self.chunk = self.plan(obs, state, graph)
            self.pointer = 0
        action = self.chunk[self.pointer]
        self.pointer += 1
        return action


def state16(obs: dict) -> np.ndarray:
    keys = [
        "robot0_base_pos",
        "robot0_base_quat",
        "robot0_base_to_eef_pos",
        "robot0_base_to_eef_quat",
        "robot0_gripper_qpos",
    ]
    return np.concatenate([np.asarray(obs[key], np.float32) for key in keys])


def dataset_to_env(action: np.ndarray) -> np.ndarray:
    output = np.zeros(12, dtype=np.float64)
    output[0:3] = action[5:8]
    output[3:6] = action[8:11]
    output[6] = action[11]
    output[7:11] = action[0:4]
    output[11] = action[4]
    return output


def make_env(seed: int):
    from robocasa.utils.env_utils import create_env

    return create_env(
        env_name="PrepareCoffee",
        split="target",
        seed=seed,
        camera_widths=256,
        camera_heights=256,
    )


def rollout(policy: ClosedLoopPolicy, seed: int, horizon: int) -> dict:
    env = make_env(seed)
    obs = env.reset()
    policy.reset()
    achieved = {"grasp": False, "place": False, "button": False}
    transitions = 0
    previous_task = None
    started = time.time()
    success = False
    for step in range(horizon):
        graph, status = online_graph(env)
        for key in achieved:
            achieved[key] = achieved[key] or status[key]
        if status["active_task"] != previous_task:
            transitions += int(previous_task is not None)
            previous_task = status["active_task"]
        action = policy.act(obs, state16(obs), graph)
        obs, _, _, _ = env.step(dataset_to_env(action))
        if env._check_success():
            success = True
            break
    env.close()
    return {
        "seed": seed,
        "success": success,
        "steps": step + 1,
        "seconds": round(time.time() - started, 2),
        "subgoals": achieved,
        "subgoal_count": sum(achieved.values()),
        "task_transitions": transitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--base-seed", type=int, default=900001)
    parser.add_argument("--horizon", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    policies = {
        condition: ClosedLoopPolicy(args.checkpoints / f"{condition}.pt", args.device)
        for condition in ["rgb", "aligned"]
    }
    result = {
        "protocol": "paired new-seed closed-loop simulator evaluation",
        "base_seed": args.base_seed,
        "trials": args.trials,
        "horizon": args.horizon,
        "conditions": {"rgb": [], "aligned": []},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for trial in range(args.trials):
        seed = args.base_seed + trial
        for condition, policy in policies.items():
            record = rollout(policy, seed, args.horizon)
            result["conditions"][condition].append(record)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(condition, record, flush=True)
    for condition, records in result["conditions"].items():
        result.setdefault("summary", {})[condition] = {
            "success_rate": sum(record["success"] for record in records) / len(records),
            "mean_subgoal_count": float(np.mean([record["subgoal_count"] for record in records])),
            "subgoal_rates": {
                key: float(np.mean([record["subgoals"][key] for record in records]))
                for key in ["grasp", "place", "button"]
            },
            "mean_steps_success": float(
                np.mean([record["steps"] for record in records if record["success"]])
            )
            if any(record["success"] for record in records)
            else None,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
