"""Causal PrepareCoffee oracle graph extraction from the live simulator.

This module intentionally uses only state available at the current rollout
step.  It reproduces the tensor schema used by the offline graph-GT training
cache without consulting episode boundaries or future trajectory frames.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from graph_world_model.groot_oracle_graph import load_oracle_graph_frame


PRIMITIVES = (
    "task/primitive/acquire_mug",
    "task/primitive/transport_mug",
    "task/primitive/align_release_mug",
    "task/primitive/press_button",
)


def _safe_bool(fn, default: bool = False) -> bool:
    try:
        return bool(fn())
    except Exception:
        return default


class PrepareCoffeeRuntimeGraph:
    """Build the exact training graph schema from a live RoboCasa environment."""

    def __init__(self, template_path: str | Path):
        with gzip.open(template_path, "rt") as stream:
            source = json.load(stream)
        self.template = {
            "scene_graph": copy.deepcopy(source["scene_graph"]),
            "task_graph": copy.deepcopy(source["task_graph"]),
            "task_scene_grounding": copy.deepcopy(source["task_scene_grounding"]),
            "frames": [],
        }
        self._highest_phase = 0

    @staticmethod
    def _pose(sim_env: Any, object_name: str) -> tuple[list[float], list[float]]:
        body_id = sim_env.obj_body_id[object_name]
        return (
            np.asarray(sim_env.sim.data.body_xpos[body_id], dtype=np.float32).tolist(),
            np.asarray(sim_env.sim.data.body_xquat[body_id], dtype=np.float32).tolist(),
        )

    @staticmethod
    def _fixture_position(fixture: Any) -> list[float]:
        pos = getattr(fixture, "pos", (0.0, 0.0, 0.0))
        return np.asarray(pos, dtype=np.float32).reshape(-1)[:3].tolist()

    def reset(self) -> None:
        self._highest_phase = 0

    def extract(self, gym_env: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        # RoboCasaGymEnv.env is the underlying Kitchen simulator.  Unwrap any
        # Gym wrappers first, but do not follow RoboCasaGymEnv.__getattr__.
        cursor = gym_env
        while hasattr(cursor, "env") and not hasattr(cursor, "obj_body_id"):
            cursor = cursor.env
        sim_env = cursor.env if hasattr(cursor, "env") and hasattr(cursor.env, "obj_body_id") else cursor

        from robocasa.utils import object_utils as OU

        machine = sim_env.get_fixture("coffee_machine")
        cabinet = sim_env.get_fixture("cab")
        mug_pos, mug_quat = self._pose(sim_env, "obj")
        distractor_pos, distractor_quat = self._pose(sim_env, "distr_cab")
        machine_pos = self._fixture_position(machine)
        cabinet_pos = self._fixture_position(cabinet)

        grasped = _safe_bool(lambda: OU.check_obj_grasped(sim_env, "obj"))
        under = _safe_bool(
            lambda: machine.check_receptacle_placement_for_pouring(sim_env, "obj")
        )
        machine_on = bool(getattr(machine, "_turned_on", False))
        success = _safe_bool(sim_env._check_success)
        distance_to_machine = float(
            np.linalg.norm(np.asarray(mug_pos) - np.asarray(machine_pos))
        )

        # Monotone causal progress prevents momentary contact loss from moving
        # the task graph backwards. No future trajectory information is used.
        if success or machine_on:
            observed_phase = 4
        elif under and not grasped:
            observed_phase = 3
        elif grasped and (under or distance_to_machine < 0.45):
            observed_phase = 2
        elif grasped:
            observed_phase = 1
        else:
            observed_phase = 0
        self._highest_phase = max(self._highest_phase, observed_phase)
        phase = self._highest_phase
        active_index = min(phase, 3)
        active_task = None if phase == 4 else PRIMITIVES[active_index]
        task_states = {
            task: ("completed" if i < phase else "active" if i == active_index and phase < 4 else "pending")
            for i, task in enumerate(PRIMITIVES)
        }

        node_state = {
            "entity/mug": {"position": mug_pos, "quaternion_wxyz": mug_quat},
            "entity/distractor": {
                "position": distractor_pos,
                "quaternion_wxyz": distractor_quat,
            },
            "fixture/cabinet": {"position": cabinet_pos},
            "fixture/coffee_machine": {"position": machine_pos},
        }
        dynamic_edges: list[list[str]] = [
            ["fixture/cabinet", "entity/distractor", "temporally_contains"]
        ]
        if grasped:
            dynamic_edges.append(["entity/robot", "entity/mug", "held_by"])
        elif under or phase >= 3:
            dynamic_edges.append(
                ["part/coffee_machine/dispenser", "entity/mug", "under"]
            )
        elif phase == 0:
            dynamic_edges.append(
                ["fixture/cabinet", "entity/mug", "temporally_contains"]
            )
        if distance_to_machine < 0.55:
            dynamic_edges.append(["entity/mug", "fixture/coffee_machine", "near"])

        frame = {
            "frame": 0,
            "node_state": node_state,
            "dynamic_edges": dynamic_edges,
            "active_task": active_task,
            "task_states": task_states,
            "predicates": {
                "success": success,
                "mug_grasped": grasped,
                "mug_under_dispenser": under,
                "machine_on": machine_on,
                "mug_machine_distance": distance_to_machine,
            },
        }
        graph = {**self.template, "frames": [frame]}
        tensors = load_oracle_graph_frame(graph, 0)
        return tensors, frame
