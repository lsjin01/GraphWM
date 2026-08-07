"""Real-compatible action/proprio evidence aligned to video graph frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_control_evidence(
    frame_count: int,
    actions_path: Path | None = None,
    proprio_path: Path | None = None,
    *,
    actions: np.ndarray | None = None,
    proprio: np.ndarray | None = None,
    frame_offset: int = 0,
) -> list[dict]:
    if actions_path is not None:
        if actions is not None:
            raise ValueError("provide actions_path or actions, not both")
        with np.load(actions_path) as payload:
            actions = np.asarray(payload["action"], dtype=np.float32)
    if proprio_path is not None:
        if proprio is not None:
            raise ValueError("provide proprio_path or proprio, not both")
        with np.load(proprio_path) as payload:
            proprio = np.asarray(payload["proprio"], dtype=np.float32)
    if frame_offset < 0:
        raise ValueError("frame_offset must be non-negative")
    for name, values in (("action", actions), ("proprio", proprio)):
        if values is not None and len(values) < frame_offset + frame_count:
            raise ValueError(
                f"{name} length {len(values)} does not match requested video "
                f"frames {frame_offset}:{frame_offset + frame_count}"
            )
    if actions is not None:
        actions = actions[frame_offset:frame_offset + frame_count]
    if proprio is not None:
        proprio = proprio[frame_offset:frame_offset + frame_count]

    output = []
    for frame in range(frame_count):
        state: dict = {}
        if actions is not None:
            action = actions[frame]
            gripper = float(action[-1])
            state.update({
                "action": [round(float(value), 6) for value in action],
                "arm_motion_norm": round(float(np.linalg.norm(action[:-1])), 6),
                "gripper_command": round(gripper, 6),
                "gripper_phase": (
                    "opening" if gripper > .5
                    else "closing" if gripper < -.5
                    else "holding"
                ),
            })
        if proprio is not None:
            state["proprio"] = [
                round(float(value), 6) for value in proprio[frame]
            ]
        output.append(state)
    return output
