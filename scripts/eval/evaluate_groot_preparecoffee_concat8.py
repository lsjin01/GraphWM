#!/usr/bin/env python3
"""Paired closed-loop GR00T evaluation with exact live graph-input traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
import torch

import robocasa  # noqa: F401 - registers Gym environments
import robocasa.wrappers.gym_wrapper  # noqa: F401 - registers robocasa/* IDs
from gr00t.eval.wrappers.multistep_wrapper import MultiStepWrapper
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy, squeeze_dict_values
from robocasa.utils.dataset_registry_utils import get_task_horizon

from graph_world_model.eval.kettleboiling_runtime_graph import (
    PRIMITIVES as KETTLE_PRIMITIVES,
    KettleBoilingRuntimeGraph,
)
from graph_world_model.eval.preparecoffee_runtime_graph import (
    PRIMITIVES as PREPARECOFFEE_PRIMITIVES,
    PrepareCoffeeRuntimeGraph,
)
from graph_world_model.groot_oracle_graph import GR00T_N1_5_OracleGraph


CAMERAS = (
    "video.robot0_agentview_left",
    "video.robot0_agentview_right",
    "video.robot0_eye_in_hand",
)
GRAPH_KEYS = (
    "oracle_scene_features",
    "oracle_scene_mask",
    "oracle_scene_edges",
    "oracle_task_features",
    "oracle_task_mask",
    "oracle_task_edges",
    "oracle_grounding",
)


class DirectRolloutPolicy(Gr00tPolicy):
    """GR00T policy with correct batching for a single non-vector Gym env."""

    def get_action(self, observations: dict[str, Any]) -> dict[str, Any]:
        obs_copy = observations.copy()
        is_batch = self._check_state_is_batched(obs_copy)
        if not is_batch:
            obs_copy = {
                key: np.expand_dims(np.asarray(value), 0)
                for key, value in obs_copy.items()
            }
        for key, value in obs_copy.items():
            if not isinstance(value, np.ndarray):
                obs_copy[key] = np.asarray(value)
        normalized = self.apply_transforms(obs_copy)
        action = self._get_unnormalized_action(
            self._get_action_from_normalized_input(normalized)
        )
        return squeeze_dict_values(action) if not is_batch else action


class OracleGraphPolicy(DirectRolloutPolicy):
    """GR00T policy that preserves live graph tensors across data transforms."""

    def _load_model(self, model_path: str) -> None:
        model = GR00T_N1_5_OracleGraph.from_pretrained(
            model_path, torch_dtype=torch.bfloat16
        )
        model.eval().to(device=self.device)
        self.model = model

    def get_action(self, observations: dict[str, Any]) -> dict[str, Any]:
        graph = {key: observations[key] for key in GRAPH_KEYS}
        regular = {key: value for key, value in observations.items() if key not in GRAPH_KEYS}
        obs_copy = {
            key: np.expand_dims(np.asarray(value), 0) for key, value in regular.items()
        }
        normalized = self.apply_transforms(obs_copy)
        for key, value in graph.items():
            normalized[key] = torch.as_tensor(value).unsqueeze(0).to(self.device)
        action = self._get_unnormalized_action(
            self._get_action_from_normalized_input(normalized)
        )
        return squeeze_dict_values(action)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--task", choices=("PrepareCoffee", "KettleBoiling"), default="PrepareCoffee"
    )
    parser.add_argument("--condition", choices=("baseline", "oracle_current"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--split", choices=("pretrain", "target"), default="target")
    parser.add_argument("--n-action-steps", type=int, default=16)
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-policy-steps", type=int, default=None)
    parser.add_argument(
        "--template",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def _make_policy(args: argparse.Namespace) -> Gr00tPolicy:
    config = DATA_CONFIG_MAP["panda_omron"]
    cls = OracleGraphPolicy if args.condition == "oracle_current" else DirectRolloutPolicy
    return cls(
        model_path=str(args.model_path),
        embodiment_tag="new_embodiment",
        modality_config=config.modality_config(),
        modality_transform=config.transform(),
        denoising_steps=args.denoising_steps,
        device=args.device,
    )


def _unwrap_gym_env(env: gym.Env) -> Any:
    cursor = env
    while isinstance(cursor, gym.Wrapper):
        cursor = cursor.env
    return cursor


def _panel(
    images: list[np.ndarray],
    frame: dict[str, Any],
    condition: str,
    seed: int,
    primitives: tuple[str, ...],
) -> np.ndarray:
    views = [cv2.cvtColor(image, cv2.COLOR_RGB2BGR) for image in images]
    top = np.concatenate(views, axis=1)
    canvas = np.full((top.shape[0] + 255, top.shape[1], 3), 245, np.uint8)
    canvas[: top.shape[0]] = top
    labels = ("agent-left", "agent-right", "wrist")
    for i, label in enumerate(labels):
        cv2.putText(canvas, label, (i * 256 + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1)

    y0 = top.shape[0] + 26
    active = frame.get("active_task") or "completed"
    cv2.putText(
        canvas,
        f"{condition} | seed {seed} | LIVE POLICY GRAPH INPUT",
        (12, y0),
        cv2.FONT_HERSHEY_SIMPLEX,
        .58,
        (10, 10, 10),
        2,
    )
    cv2.putText(canvas, f"active: {active.split('/')[-1]}", (12, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 80, 220), 2)
    states = frame["task_states"]
    for i, task in enumerate(primitives):
        state = states[task]
        color = (30, 150, 30) if state == "completed" else (0, 80, 220) if state == "active" else (130, 130, 130)
        x = 12 + i * 188
        cv2.rectangle(canvas, (x, y0 + 50), (x + 168, y0 + 91), color, 2)
        cv2.putText(canvas, task.split("/")[-1], (x + 4, y0 + 68), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)
        cv2.putText(canvas, state, (x + 4, y0 + 85), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)

    predicates = frame["predicates"]
    def format_predicate(value: Any) -> str:
        if isinstance(value, (bool, np.bool_)):
            return str(int(value))
        if isinstance(value, (float, np.floating)):
            return f"{value:.2f}"
        return str(value)

    pred_text = " | ".join(
        f"{key}={format_predicate(value)}" for key, value in predicates.items()
    )
    cv2.putText(canvas, pred_text, (12, y0 + 121), cv2.FONT_HERSHEY_SIMPLEX, .42, (50, 50, 50), 1)
    edges = ", ".join(f"{a.split('/')[-1]} -{r}-> {b.split('/')[-1]}" for a, b, r in frame["dynamic_edges"])
    cv2.putText(canvas, edges[:115], (12, y0 + 150), cv2.FONT_HERSHEY_SIMPLEX, .38, (60, 60, 60), 1)
    cv2.putText(
        canvas,
        "Graph is policy input" if condition == "oracle_current" else "Graph shown for diagnosis only (baseline input: RGB+state+instruction)",
        (12, y0 + 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        .48,
        (130, 30, 30),
        2,
    )
    return canvas


def _write_video(path: Path, frames: list[np.ndarray], fps: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer: {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policy = _make_policy(args)
    results = []
    saved_outcomes: set[str] = set()
    if args.task == "KettleBoiling":
        graph_builder_cls = KettleBoilingRuntimeGraph
        primitives = KETTLE_PRIMITIVES
    else:
        graph_builder_cls = PrepareCoffeeRuntimeGraph
        primitives = PREPARECOFFEE_PRIMITIVES
    template = args.template or Path(
        f"outputs/graph_gt/{args.task}/episode_000000.graph_gt.json.gz"
    )

    for seed in args.seeds:
        base = gym.make(f"robocasa/{args.task}", split=args.split, enable_render=True)
        env = MultiStepWrapper(
            base,
            video_delta_indices=policy.video_delta_indices,
            state_delta_indices=policy.state_delta_indices,
            n_action_steps=args.n_action_steps,
            max_episode_steps=get_task_horizon(args.task),
        )
        graph_builder = graph_builder_cls(template)
        obs, _ = env.reset(seed=seed)
        graph_builder.reset()
        episode_frames: list[np.ndarray] = []
        success = False
        policy_steps = 0
        while True:
            graph, graph_frame = graph_builder.extract(_unwrap_gym_env(env))
            images = [np.asarray(obs[key][-1]) for key in CAMERAS]
            episode_frames.append(
                _panel(images, graph_frame, args.condition, seed, primitives)
            )
            policy_obs = dict(obs)
            if args.condition == "oracle_current":
                policy_obs.update(graph)
            action = policy.get_action(policy_obs)
            obs, reward, terminated, truncated, info = env.step(action)
            success |= bool(reward > 0) or bool(np.asarray(info.get("success", False)).any())
            policy_steps += 1
            if terminated or truncated or (
                args.max_policy_steps is not None and policy_steps >= args.max_policy_steps
            ):
                break
        outcome = "success" if success else "failure"
        if outcome not in saved_outcomes:
            video_path = args.output_dir / "candidates" / f"{args.condition}_{outcome}_seed{seed}.mp4"
            _write_video(video_path, episode_frames)
            saved_outcomes.add(outcome)
        result = {"seed": seed, "success": success, "policy_steps": policy_steps}
        results.append(result)
        with open(args.output_dir / "results.json", "w") as stream:
            json.dump(
                {
                    "condition": args.condition,
                    "task": args.task,
                    "checkpoint": str(args.model_path),
                    "split": args.split,
                    "results": results,
                    "success_rate": float(np.mean([item["success"] for item in results])),
                },
                stream,
                indent=2,
            )
        print(f"seed={seed} success={success} running_sr={np.mean([r['success'] for r in results]):.3f}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
