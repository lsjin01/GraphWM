"""Causal KettleBoiling oracle graph extraction from the live simulator."""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from graph_world_model.groot_oracle_graph import load_oracle_graph_frame


PRIMITIVES = (
    "task/primitive/acquire_kettle",
    "task/primitive/transport_kettle",
    "task/primitive/place_kettle_on_burner",
    "task/primitive/turn_on_burner",
)


def _safe_bool(fn, default: bool = False) -> bool:
    try:
        return bool(fn())
    except Exception:
        return default


class KettleBoilingRuntimeGraph:
    """Build the training graph schema using only the current simulator state."""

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
        return np.asarray(
            getattr(fixture, "pos", (0.0, 0.0, 0.0)), dtype=np.float32
        ).reshape(-1)[:3].tolist()

    def reset(self) -> None:
        self._highest_phase = 0

    def extract(self, gym_env: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        cursor = getattr(gym_env, "unwrapped", gym_env)
        sim_env = (
            cursor.env
            if hasattr(cursor, "env") and hasattr(cursor.env, "obj_body_id")
            else cursor
        )

        from robocasa.utils import object_utils as OU

        stove = sim_env.stove
        counter = sim_env.counter
        kettle_pos, kettle_quat = self._pose(sim_env, "obj")
        distractor_pos, distractor_quat = self._pose(sim_env, "stove_distr")
        stove_pos = self._fixture_position(stove)
        counter_pos = self._fixture_position(counter)
        kettle_xy = np.asarray(kettle_pos[:2], dtype=np.float32)

        holding = _safe_bool(lambda: OU.check_obj_grasped(sim_env, "obj"))
        on_stove = _safe_bool(
            lambda: OU.check_obj_fixture_contact(sim_env, "obj", stove)
        )
        on_counter = _safe_bool(
            lambda: OU.check_obj_fixture_contact(sim_env, "obj", counter)
        )
        distractor_on_stove = _safe_bool(
            lambda: OU.check_obj_fixture_contact(sim_env, "stove_distr", stove)
        )
        knobs_state = stove.get_knobs_state(env=sim_env)
        burner_location = None
        burner_distance = None
        if on_stove:
            for location, site in stove.burner_sites.items():
                if site is None:
                    continue
                site_xy = np.asarray(
                    sim_env.sim.data.get_site_xpos(site.get("name"))
                )[:2]
                distance = float(np.linalg.norm(site_xy - kettle_xy))
                if burner_distance is None or distance < burner_distance:
                    burner_location = location
                    burner_distance = distance
        on_burner = burner_distance is not None and burner_distance < 0.15
        burner_on = bool(
            on_burner
            and burner_location in knobs_state
            and stove.is_burner_on(env=sim_env, burner_loc=burner_location)
        )
        success = _safe_bool(sim_env._check_success)
        distance_to_stove = float(
            np.linalg.norm(kettle_xy - np.asarray(stove_pos[:2]))
        )

        if success or burner_on:
            observed_phase = 4
        elif on_burner and not holding:
            observed_phase = 3
        elif holding and (on_burner or distance_to_stove < 0.48):
            observed_phase = 2
        elif holding:
            observed_phase = 1
        else:
            observed_phase = 0
        self._highest_phase = max(self._highest_phase, observed_phase)
        phase = self._highest_phase
        active_index = min(phase, 3)
        active_task = None if phase == 4 else PRIMITIVES[active_index]
        task_states = {
            task: (
                "completed"
                if index < phase
                else "active"
                if index == active_index and phase < 4
                else "pending"
            )
            for index, task in enumerate(PRIMITIVES)
        }

        dynamic_edges: list[list[str]] = []
        if holding:
            dynamic_edges.append(["entity/robot", "entity/kettle", "holds"])
        elif on_burner:
            dynamic_edges.append(
                ["part/stove/burner", "entity/kettle", "supports"]
            )
        elif on_stove:
            dynamic_edges.append(["fixture/stove", "entity/kettle", "supports"])
        elif on_counter:
            dynamic_edges.append(
                ["fixture/counter", "entity/kettle", "supports"]
            )
        if burner_on:
            dynamic_edges.append(
                ["part/stove/knob", "part/stove/burner", "activates"]
            )
        if distractor_on_stove:
            dynamic_edges.append(
                ["fixture/stove", "entity/distractor", "supports"]
            )

        predicates = {
            "success": success,
            "kettle_on_counter": on_counter,
            "kettle_on_stove": on_stove,
            "kettle_on_burner": on_burner,
            "kettle_burner_location": burner_location,
            "kettle_burner_distance": burner_distance,
            "kettle_burner_on": burner_on,
            "gripper_kettle_far": _safe_bool(lambda: OU.gripper_obj_far(sim_env)),
            "distractor_on_stove": distractor_on_stove,
            "kettle_stove_distance": distance_to_stove,
        }
        frame = {
            "frame": 0,
            "node_state": {
                "entity/kettle": {
                    "position": kettle_pos,
                    "quaternion_wxyz": kettle_quat,
                },
                "entity/distractor": {
                    "position": distractor_pos,
                    "quaternion_wxyz": distractor_quat,
                },
                "fixture/counter": {"position": counter_pos},
                "fixture/stove": {"position": stove_pos},
                "part/stove/burner": {
                    "location": burner_location,
                    "distance": burner_distance,
                    "on": burner_on,
                },
            },
            "dynamic_edges": dynamic_edges,
            "active_task": active_task,
            "task_states": task_states,
            "predicates": predicates,
        }
        graph = {**self.template, "frames": [frame]}
        return load_oracle_graph_frame(graph, 0), frame
