"""Episode-level motion and robot-interaction evidence for observation tracks."""

from __future__ import annotations

import math

import numpy as np


def _center(box):
    return np.asarray([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def _gap(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    return math.hypot(
        max(ax1 - bx2, bx1 - ax2, 0.0),
        max(ay1 - by2, by1 - ay2, 0.0),
    )


def add_track_dynamics(cache: dict) -> dict:
    """Enrich persistent nodes without using simulator identities or state."""
    nodes = cache["graph"]["persistent_nodes"]
    frames = cache["graph"]["frames"]
    node_by_id = {node["id"]: node for node in nodes}
    states_by_id = {node["id"]: [] for node in nodes}
    for frame in frames:
        state_map = {state["id"]: state for state in frame["node_states"]}
        for identifier in states_by_id:
            states_by_id[identifier].append(state_map.get(identifier))

    robot_ids_by_camera = {}
    for node in nodes:
        if node["label"] in {"robot", "robot arm", "robot gripper"}:
            robot_ids_by_camera.setdefault(node["camera"], []).append(node["id"])

    for node in nodes:
        states = states_by_id[node["id"]]
        visible = [
            (index, state) for index, state in enumerate(states)
            if state and state.get("visible") and state.get("bbox") is not None
        ]
        centers = np.asarray([_center(state["bbox"]) for _, state in visible])
        if len(centers):
            baseline = np.median(centers[: min(10, len(centers))], axis=0)
            distances = np.linalg.norm(centers - baseline, axis=1)
            displacement = float(np.quantile(distances, .9))
            steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
            median_step = float(np.median(steps)) if len(steps) else 0.0
        else:
            displacement = median_step = 0.0

        # Camera motion makes eye-in-hand displacement weak object-motion evidence.
        camera_factor = .35 if "eye_in_hand" in node["camera"] else 1.0
        motion_score = min(1.0, max(0.0, displacement - 2 * median_step) / .22)
        motion_score *= camera_factor

        close, comparable, minimum_gap = 0, 0, 1.0
        for frame_index, state in visible:
            robot_states = [
                states_by_id[identifier][frame_index]
                for identifier in robot_ids_by_camera.get(node["camera"], [])
            ]
            robot_states = [
                item for item in robot_states
                if item and item.get("visible") and item.get("bbox") is not None
            ]
            if not robot_states or node["id"] in robot_ids_by_camera.get(node["camera"], []):
                continue
            gap = min(_gap(state["bbox"], item["bbox"]) for item in robot_states)
            minimum_gap = min(minimum_gap, gap)
            comparable += 1
            close += gap <= .06
        interaction_fraction = close / comparable if comparable else 0.0
        interaction_score = min(
            1.0,
            .65 * interaction_fraction
            + .35 * max(0.0, 1.0 - minimum_gap / .18),
        )
        visibility_ratio = len(visible) / max(1, len(frames))
        detector_score = float(node.get("detector_score", 0.0))
        task_relevance = (
            .48 * detector_score
            + .27 * interaction_score
            + .20 * motion_score
            + .05 * visibility_ratio
        )
        node["track_dynamics"] = {
            "visible_frames": len(visible),
            "visibility_ratio": round(visibility_ratio, 4),
            "p90_center_displacement": round(displacement, 4),
            "median_center_step": round(median_step, 4),
            "camera_motion_discount": camera_factor,
            "motion_score": round(motion_score, 4),
            "robot_comparable_frames": comparable,
            "robot_close_fraction": round(interaction_fraction, 4),
            "minimum_robot_gap": (
                round(minimum_gap, 4) if comparable else None
            ),
            "interaction_score": round(interaction_score, 4),
        }
        node["task_relevance_score"] = round(task_relevance, 4)

    cache.setdefault("provenance", {})["track_dynamics"] = {
        "source": "visual_tracks_only",
        "uses_simulator_state": False,
        "eye_in_hand_motion_discount": .35,
    }
    return cache
