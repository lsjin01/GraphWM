"""Compact full-frame observation-graph cache construction."""

from __future__ import annotations

import re
from collections.abc import Sequence

import cv2
import numpy as np


def deduplicate_detections(detections: Sequence[dict]) -> list[dict]:
    """Remove exact generative-detector repetitions without semantic guessing."""
    unique: dict[tuple, dict] = {}
    for detection in detections:
        box = tuple(round(float(value), 4) for value in detection["bbox"])
        key = (detection["camera"], detection["label"].strip().lower(), box)
        unique.setdefault(key, {**detection, "bbox": list(box)})
    return list(unique.values())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _features(gray: np.ndarray, box: np.ndarray, maximum: int = 32) -> np.ndarray:
    height, width = gray.shape
    x1, y1, x2, y2 = box
    mask = np.zeros_like(gray)
    xa, xb = sorted((max(0, int(x1)), min(width, int(x2))))
    ya, yb = sorted((max(0, int(y1)), min(height, int(y2))))
    if xb - xa >= 2 and yb - ya >= 2:
        mask[ya:yb, xa:xb] = 255
    points = cv2.goodFeaturesToTrack(
        gray, maxCorners=maximum, qualityLevel=0.01, minDistance=3, mask=mask
    )
    if points is not None and len(points) >= 4:
        return points.astype(np.float32)
    # Textureless fixtures still need stable support points.
    xs = np.linspace(xa + 1, max(xa + 1, xb - 2), 4)
    ys = np.linspace(ya + 1, max(ya + 1, yb - 2), 4)
    return np.asarray([(x, y) for y in ys for x in xs], np.float32).reshape(-1, 1, 2)


def _clamp_box(box: np.ndarray, width: int, height: int) -> np.ndarray:
    box[[0, 2]] = np.clip(box[[0, 2]], 0, width - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0, height - 1)
    if box[2] < box[0]:
        box[0], box[2] = box[2], box[0]
    if box[3] < box[1]:
        box[1], box[3] = box[3], box[1]
    return box


def _step_box(previous: np.ndarray, current: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, float]:
    points = _features(previous, box)
    forward, status, error = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(21, 21), maxLevel=3
    )
    if forward is None:
        return box.copy(), 0.0
    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, forward, None, winSize=(21, 21), maxLevel=3
    )
    if backward is None:
        return box.copy(), 0.0
    fb_error = np.linalg.norm(backward.reshape(-1, 2) - points.reshape(-1, 2), axis=1)
    valid = (status.ravel() > 0) & (back_status.ravel() > 0) & (fb_error < 2.0)
    if valid.sum() < 3:
        return box.copy(), 0.0
    shifts = forward.reshape(-1, 2)[valid] - points.reshape(-1, 2)[valid]
    dx, dy = np.median(shifts, axis=0)
    moved = box + np.asarray([dx, dy, dx, dy], dtype=np.float32)
    median_error = float(np.median(error.ravel()[valid]))
    confidence = float(min(1.0, valid.sum() / 12.0) * np.exp(-median_error / 25.0))
    return _clamp_box(moved, current.shape[1], current.shape[0]), confidence


def track_box(
    grays: Sequence[np.ndarray], anchor_frame: int, normalized_box: Sequence[float]
) -> list[dict]:
    """Track one anchor box through every frame with bidirectional LK flow."""
    height, width = grays[0].shape
    scale = np.asarray([width, height, width, height], dtype=np.float32)
    anchor = _clamp_box(np.asarray(normalized_box, np.float32) * scale, width, height)
    states: list[dict | None] = [None] * len(grays)
    states[anchor_frame] = {"bbox": list(map(float, anchor / scale)), "confidence": 1.0}

    for direction in (1, -1):
        box = anchor.copy()
        index = anchor_frame
        while 0 <= index + direction < len(grays):
            next_index = index + direction
            box, confidence = _step_box(grays[index], grays[next_index], box)
            states[next_index] = {
                "bbox": [round(float(value), 5) for value in box / scale],
                "confidence": round(confidence, 4),
            }
            index = next_index
    return states  # type: ignore[return-value]


def spatial_relations(states: Sequence[dict], node_by_id: dict[str, dict]) -> list[list[str]]:
    """Compute conservative, camera-local 2-D graph edges."""
    visible = [state for state in states if state["confidence"] >= 0.08]
    edges: set[tuple[str, str, str]] = set()
    for index, first in enumerate(visible):
        a = first["bbox"]
        for second in visible[index + 1 :]:
            if node_by_id[first["id"]]["camera"] != node_by_id[second["id"]]["camera"]:
                continue
            b = second["bbox"]
            acx, bcx = (a[0] + a[2]) / 2, (b[0] + b[2]) / 2
            if abs(acx - bcx) > 0.15:
                left, right = (first, second) if acx < bcx else (second, first)
                edges.add((left["id"], "left_of_2d", right["id"]))
            intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                0, min(a[3], b[3]) - max(a[1], b[1])
            )
            area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
            area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
            if intersection / area_a > 0.8 and area_a < area_b:
                edges.add((first["id"], "inside_2d", second["id"]))
            elif intersection / area_b > 0.8 and area_b < area_a:
                edges.add((second["id"], "inside_2d", first["id"]))
    return [list(edge) for edge in sorted(edges)]

