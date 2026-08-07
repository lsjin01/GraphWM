#!/usr/bin/env python3
"""Render aligned RoboCasa RGB, oracle scene/task graphs, and grounding to MP4."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)
CAMERA_LABELS = ("agent-left", "agent-right", "wrist")
CANVAS_W, CANVAS_H = 1920, 1080
GRAPH_X0 = 800


def _short(node_id: str) -> str:
    return node_id.rsplit("/", 1)[-1].replace("_", " ")


def _load_json(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def _load_cameras(root: Path, task: str, episode: int) -> dict[str, np.ndarray]:
    episode_name = f"episode_{episode:06d}.npy"
    result = {}
    for camera in CAMERAS:
        path = (
            root / task / "videos" / "chunk-000"
            / f"observation.images.{camera}" / episode_name
        )
        if not path.exists():
            raise FileNotFoundError(path)
        result[camera] = np.load(path, mmap_mode="r")
    return result


def _node_positions(nodes: list[dict[str, Any]], box: tuple[int, int, int, int]) -> dict[str, tuple[int, int]]:
    x0, y0, x1, y1 = box
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        by_level[int(node.get("level", 0))].append(node)
    levels = sorted(by_level)
    positions = {}
    for row, level in enumerate(levels):
        group = by_level[level]
        y = y0 + int((row + .5) * (y1 - y0) / len(levels))
        for col, node in enumerate(group):
            x = x0 + int((col + .5) * (x1 - x0) / len(group))
            positions[node["id"]] = (x, y)
    return positions


def _line_label(canvas: np.ndarray, a: tuple[int, int], b: tuple[int, int], label: str,
                color: tuple[int, int, int], thickness: int = 1) -> None:
    cv2.arrowedLine(canvas, a, b, color, thickness, cv2.LINE_AA, tipLength=.025)
    mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
    cv2.putText(canvas, label, (mx + 3, my - 3), cv2.FONT_HERSHEY_SIMPLEX,
                .31, color, 1, cv2.LINE_AA)


def _dashed_line(canvas: np.ndarray, a: tuple[int, int], b: tuple[int, int],
                 color: tuple[int, int, int]) -> None:
    delta = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    length = float(np.linalg.norm(delta))
    if length == 0:
        return
    unit = delta / length
    for start in np.arange(0, length, 14):
        p0 = np.asarray(a) + unit * start
        p1 = np.asarray(a) + unit * min(start + 8, length)
        cv2.line(canvas, tuple(p0.astype(int)), tuple(p1.astype(int)), color, 1, cv2.LINE_AA)


def _draw_node(canvas: np.ndarray, position: tuple[int, int], label: str,
               color: tuple[int, int, int], active: bool = False) -> None:
    x, y = position
    width = max(94, min(178, 18 + len(label) * 8))
    cv2.rectangle(canvas, (x - width // 2, y - 18), (x + width // 2, y + 18),
                  color, -1 if active else 2, cv2.LINE_AA)
    text_color = (255, 255, 255) if active else color
    cv2.putText(canvas, label[:22], (x - width // 2 + 6, y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, .39, text_color, 1, cv2.LINE_AA)


def _task_status(frame: dict[str, Any], node_id: str) -> str:
    if node_id in frame.get("task_states", {}):
        return frame["task_states"][node_id]
    primitive_states = frame.get("task_states", {})
    if not primitive_states:
        return "pending"
    return "completed" if all(v == "completed" for v in primitive_states.values()) else "context"


def _draw_graph(canvas: np.ndarray, doc: dict[str, Any], frame: dict[str, Any]) -> None:
    scene_nodes = doc["scene_graph"]["nodes"]
    task_nodes = doc["task_graph"]["nodes"]
    task_pos = _node_positions(task_nodes, (GRAPH_X0 + 25, 55, CANVAS_W - 25, 570))
    scene_pos = _node_positions(scene_nodes, (GRAPH_X0 + 25, 735, CANVAS_W - 25, 1030))

    cv2.putText(canvas, "TASK GRAPH", (GRAPH_X0 + 18, 35), cv2.FONT_HERSHEY_SIMPLEX,
                .72, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, "SCENE GRAPH", (GRAPH_X0 + 18, 710), cv2.FONT_HERSHEY_SIMPLEX,
                .72, (30, 30, 30), 2, cv2.LINE_AA)

    for source, target, relation in doc["task_graph"]["edges"]:
        _line_label(canvas, task_pos[source], task_pos[target], relation,
                    (176, 116, 30) if relation == "precedes" else (155, 155, 155))
    for source, target, relation in doc["scene_graph"]["static_edges"]:
        _line_label(canvas, scene_pos[source], scene_pos[target], relation, (165, 165, 165))
    for source, target, relation in frame.get("dynamic_edges", []):
        _line_label(canvas, scene_pos[source], scene_pos[target], relation, (30, 150, 30), 3)

    for task_id, scene_id, _ in doc["task_scene_grounding"]:
        _dashed_line(canvas, task_pos[task_id], scene_pos[scene_id], (190, 45, 175))
    cv2.putText(canvas, "- - grounds_to - -", (GRAPH_X0 + 18, 675),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (190, 45, 175), 1, cv2.LINE_AA)

    status_colors = {
        "pending": (145, 145, 145), "active": (20, 105, 235),
        "completed": (35, 155, 45), "context": (170, 120, 35),
    }
    for node in task_nodes:
        status = _task_status(frame, node["id"])
        _draw_node(canvas, task_pos[node["id"]], _short(node["id"]),
                   status_colors[status], node["id"] == frame.get("active_task"))
    kind_colors = {"scene": (110, 70, 20), "agent": (175, 85, 25),
                   "object": (185, 95, 25), "fixture": (105, 90, 190),
                   "part": (175, 65, 165)}
    for node in scene_nodes:
        _draw_node(canvas, scene_pos[node["id"]], node["label"],
                   kind_colors.get(node["kind"], (90, 90, 90)))


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _draw_left_panel(canvas: np.ndarray, images: list[np.ndarray], doc: dict[str, Any],
                     frame: dict[str, Any]) -> None:
    for index, (image, label) in enumerate(zip(images, CAMERA_LABELS)):
        x = index * 256
        canvas[:256, x:x + 256] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        cv2.rectangle(canvas, (x, 0), (x + 255, 255), (255, 255, 255), 1)
        cv2.putText(canvas, label, (x + 8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(canvas, f"{doc['task']} | episode {doc['episode']:06d} | ORACLE GT",
                (15, 300), cv2.FONT_HERSHEY_SIMPLEX, .8, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"frame {frame['frame']:04d}/{len(doc['frames']) - 1:04d}   t={frame['timestamp']:.2f}s",
                (15, 334), cv2.FONT_HERSHEY_SIMPLEX, .62, (45, 45, 45), 1, cv2.LINE_AA)
    for i, line in enumerate(_wrap(doc["instruction"], 78)):
        cv2.putText(canvas, line, (15, 375 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (50, 50, 50), 1, cv2.LINE_AA)

    active = _short(frame["active_task"]) if frame.get("active_task") else "completed"
    cv2.putText(canvas, f"ACTIVE TASK: {active}", (15, 445), cv2.FONT_HERSHEY_SIMPLEX,
                .68, (20, 105, 235) if frame.get("active_task") else (35, 155, 45), 2, cv2.LINE_AA)
    y = 485
    for task_id, status in frame.get("task_states", {}).items():
        color = (35, 155, 45) if status == "completed" else (20, 105, 235) if status == "active" else (130, 130, 130)
        cv2.putText(canvas, f"{_short(task_id):30s} {status}", (28, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
        y += 27

    cv2.putText(canvas, "PREDICATES", (15, y + 14), cv2.FONT_HERSHEY_SIMPLEX,
                .58, (25, 25, 25), 2, cv2.LINE_AA)
    y += 45
    for key, value in frame.get("predicates", {}).items():
        if isinstance(value, float):
            value = f"{value:.3f}"
        cv2.putText(canvas, f"{key}: {value}", (28, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .44, (45, 45, 45), 1, cv2.LINE_AA)
        y += 23

    delta = frame.get("edge_delta") or {"added": [], "removed": []}
    cv2.putText(canvas, "TIMESTEP DELTA", (410, 445), cv2.FONT_HERSHEY_SIMPLEX,
                .58, (25, 25, 25), 2, cv2.LINE_AA)
    dy = 477
    task_delta = frame.get("task_delta")
    if task_delta:
        cv2.putText(canvas, f"task: {_short(task_delta.get('from') or 'start')} -> {_short(task_delta.get('to') or 'done')}",
                    (410, dy), cv2.FONT_HERSHEY_SIMPLEX, .40, (20, 105, 235), 1, cv2.LINE_AA)
        dy += 26
    for sign, key, color in (("+", "added", (35, 155, 45)), ("-", "removed", (35, 35, 190))):
        for source, target, relation in delta[key]:
            text = f"{sign} {_short(source)} -{relation}-> {_short(target)}"
            cv2.putText(canvas, text[:46], (410, dy), cv2.FONT_HERSHEY_SIMPLEX,
                        .37, color, 1, cv2.LINE_AA)
            dy += 24

    cv2.putText(canvas, "EVENT BOUNDARIES", (410, max(dy + 28, 650)),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (25, 25, 25), 2, cv2.LINE_AA)
    ey = max(dy + 58, 680)
    for name, boundary in doc["event_boundaries"].items():
        passed = frame["frame"] >= boundary
        cv2.putText(canvas, f"{'[x]' if passed else '[ ]'} {name}: {boundary}", (420, ey),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (35, 145, 45) if passed else (110, 110, 110), 1, cv2.LINE_AA)
        ey += 24


def _audit(doc: dict[str, Any], cameras: dict[str, np.ndarray]) -> dict[str, Any]:
    frames = doc["frames"]
    scene_ids = {node["id"] for node in doc["scene_graph"]["nodes"]}
    task_ids = {node["id"] for node in doc["task_graph"]["nodes"]}
    errors = []
    counts = {camera: int(len(array)) for camera, array in cameras.items()}
    if any(count != len(frames) for count in counts.values()):
        errors.append(f"RGB/GT length mismatch: gt={len(frames)}, rgb={counts}")
    if [frame["frame"] for frame in frames] != list(range(len(frames))):
        errors.append("frame indices are not contiguous from zero")
    for source, target, _ in doc["scene_graph"]["static_edges"]:
        if source not in scene_ids or target not in scene_ids:
            errors.append(f"invalid static scene edge: {source}->{target}")
    for source, target, _ in doc["task_graph"]["edges"]:
        if source not in task_ids or target not in task_ids:
            errors.append(f"invalid task edge: {source}->{target}")
    for task_id, scene_id, _ in doc["task_scene_grounding"]:
        if task_id not in task_ids or scene_id not in scene_ids:
            errors.append(f"invalid grounding: {task_id}->{scene_id}")
    transitions = []
    previous = object()
    for frame in frames:
        active = frame.get("active_task")
        if active != previous:
            transitions.append({"frame": frame["frame"], "active_task": active})
            previous = active
        if active is not None and active not in task_ids:
            errors.append(f"frame {frame['frame']}: unknown active task {active}")
        for source, target, _ in frame.get("dynamic_edges", []):
            if source not in scene_ids or target not in scene_ids:
                errors.append(f"frame {frame['frame']}: invalid dynamic edge {source}->{target}")
    return {
        "task": doc["task"], "episode": doc["episode"], "gt_frames": len(frames),
        "rgb_frames": counts, "frame_alignment_ok": not errors,
        "active_task_transitions": transitions,
        "event_boundaries": doc["event_boundaries"],
        "grounding_edge_count": len(doc["task_scene_grounding"]),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="*.graph_gt.json[.gz]")
    parser.add_argument("--decoded-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--fps", type=float, default=20.0)
    args = parser.parse_args()

    doc = _load_json(args.input)
    cameras = _load_cameras(args.decoded_root, doc["task"], int(doc["episode"]))
    audit = _audit(doc, cameras)
    if audit["errors"]:
        raise ValueError("; ".join(audit["errors"][:10]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (CANVAS_W, CANVAS_H))
    if not writer.isOpened():
        raise RuntimeError(f"could not create MP4: {args.output}")
    for frame in doc["frames"]:
        index = int(frame["frame"])
        canvas = np.full((CANVAS_H, CANVAS_W, 3), 247, dtype=np.uint8)
        images = [cameras[camera][index] for camera in CAMERAS]
        _draw_left_panel(canvas, images, doc, frame)
        _draw_graph(canvas, doc, frame)
        writer.write(canvas)
    writer.release()

    audit_path = args.audit_output or args.output.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"video": str(args.output), "audit": str(audit_path), **audit}, indent=2))


if __name__ == "__main__":
    main()
