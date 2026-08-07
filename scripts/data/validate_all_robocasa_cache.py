#!/usr/bin/env python3
"""Strict coverage and tensor-contract audit for the all-RoboCasa WM cache."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np


REQUIRED = {
    "observation_tokens", "instruction_tokens", "scene_nodes", "scene_adj",
    "scene_types", "scene_mask", "task_static_nodes", "task_status", "task_adj",
    "task_types", "task_mask", "grounding", "target_index", "target_valid",
    "task_name", "scene_labels", "adapter_version",
}
EPISODE = re.compile(r"episode_(\d+)\.(?:parquet|npz)$")


def source_episodes(root: Path) -> dict[str, set[int]]:
    result: dict[str, set[int]] = {}
    for task in sorted(path for path in root.iterdir() if path.is_dir()):
        ids = {
            int(match.group(1))
            for path in task.glob("*/lerobot/data/*/episode_*.parquet")
            if (match := EPISODE.match(path.name))
        }
        if ids:
            result[task.name] = ids
    return result


def cached_episodes(root: Path) -> dict[str, set[int]]:
    result: dict[str, set[int]] = {}
    for path in root.glob("*/episode_*.npz"):
        match = EPISODE.match(path.name)
        if match:
            result.setdefault(path.parent.name, set()).add(int(match.group(1)))
    return result


def check_episode(path: Path, task: str) -> tuple[int, int, int, int, int, int, int, int]:
    with np.load(path, allow_pickle=False) as data:
        missing = REQUIRED.difference(data.files)
        if missing:
            raise ValueError(f"missing keys {sorted(missing)}")
        if int(data["adapter_version"]) != 2:
            raise ValueError("expected adapter_version=2")
        steps = data["observation_tokens"].shape[0]
        scene_n = data["scene_nodes"].shape[1]
        task_n = data["task_static_nodes"].shape[0]
        expected = {
            "observation_tokens": (steps, 4, 512),
            "instruction_tokens": (1, 512),
            "scene_nodes": (steps, scene_n, 521),
            "scene_adj": (steps, scene_n, scene_n),
            "scene_types": (scene_n,),
            "scene_mask": (scene_n,),
            "task_static_nodes": (task_n, 513),
            "task_status": (steps, task_n, 4),
            "task_adj": (task_n, task_n),
            "task_types": (task_n,),
            "task_mask": (task_n,),
            "grounding": (steps, scene_n, task_n),
            "target_index": (steps,),
            "target_valid": (steps,),
        }
        wrong = {key: (data[key].shape, shape) for key, shape in expected.items()
                 if data[key].shape != shape}
        if wrong:
            raise ValueError(f"shape mismatch {wrong}")
        if steps < 2 or not np.array_equal(data["target_index"][:-1], np.arange(1, steps)):
            raise ValueError("invalid next-waypoint targets")
        if data["target_valid"].sum() != steps - 1 or bool(data["target_valid"][-1]):
            raise ValueError("invalid target_valid mask")
        if str(data["task_name"].item()) != task:
            raise ValueError("task_name does not match cache directory")
        scene_used, task_used = int(data["scene_mask"].sum()), int(data["task_mask"].sum())
        if not (2 <= scene_used <= scene_n and 3 <= task_used <= task_n):
            raise ValueError("invalid graph node masks")
        if data["scene_labels"].shape != (scene_used,):
            raise ValueError("scene label count does not match scene mask")
        scene_edge_changes = int(np.any(
            data["scene_adj"][1:] != data["scene_adj"][:-1], axis=(1, 2)).sum())
        scene_node_changes = int(np.any(
            data["scene_nodes"][1:] != data["scene_nodes"][:-1], axis=(1, 2)).sum())
        task_node_changes = int(np.any(
            data["task_status"][1:] != data["task_status"][:-1], axis=(1, 2)).sum())
        grounded_transitions = int(np.any(
            data["grounding"][:-1], axis=(1, 2)).sum())
        return (steps - 1, scene_used, task_used, int(data["grounding"].sum()),
                scene_edge_changes, scene_node_changes, task_node_changes,
                grounded_transitions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()

    source, cached = source_episodes(args.data_root), cached_episodes(args.cache_root)
    if source.keys() != cached.keys():
        raise SystemExit(f"task coverage mismatch: missing={sorted(source.keys()-cached.keys())}, "
                         f"extra={sorted(cached.keys()-source.keys())}")
    coverage_errors = []
    for task in source:
        if source[task] != cached[task]:
            coverage_errors.append({"task": task,
                                    "missing": sorted(source[task] - cached[task]),
                                    "extra": sorted(cached[task] - source[task])})
    if coverage_errors:
        raise SystemExit(f"episode coverage mismatch: {coverage_errors[:3]}")

    splits, transitions = Counter(), Counter()
    scene_counts, task_counts, groundings = [], [], 0
    dynamics = Counter()
    task_quality: dict[str, Counter] = {task: Counter() for task in source}
    for task in sorted(source):
        for episode in sorted(source[task]):
            path = args.cache_root / task / f"episode_{episode:06d}.npz"
            try:
                (n, scene_n, task_n, grounded, scene_edges, scene_nodes,
                 task_nodes, grounded_steps) = check_episode(path, task)
            except Exception as error:
                raise SystemExit(f"invalid cache {path}: {error}") from error
            split = "train" if episode % 10 < 8 else ("val" if episode % 10 == 8 else "test")
            splits[split] += 1; transitions[split] += n
            scene_counts.append(scene_n); task_counts.append(task_n); groundings += grounded
            values = {
                "transitions": n, "scene_edge_changed": scene_edges,
                "scene_node_changed": scene_nodes, "task_node_changed": task_nodes,
                "grounded_transitions": grounded_steps,
            }
            dynamics.update(values); task_quality[task].update(values)

    empty_quality = [task for task, values in task_quality.items()
                     if values["task_node_changed"] == 0 or values["grounded_transitions"] == 0]
    if empty_quality:
        raise SystemExit(f"tasks without temporal task dynamics or grounding: {empty_quality}")

    manifest = {
        "schema_version": 1,
        "data_root": str(args.data_root.resolve()),
        "cache_root": str(args.cache_root.resolve()),
        "tasks": len(source),
        "episodes": sum(map(len, source.values())),
        "episodes_by_split": dict(splits),
        "transitions_by_split": dict(transitions),
        "scene_nodes": {"min": min(scene_counts), "max": max(scene_counts),
                        "mean": float(np.mean(scene_counts))},
        "task_nodes": {"min": min(task_counts), "max": max(task_counts),
                       "mean": float(np.mean(task_counts))},
        "grounding_edges": groundings,
        "transition_quality": dict(dynamics),
        "tasks_detail": {task: len(ids) for task, ids in sorted(source.items())},
        "task_quality": {task: dict(values) for task, values in sorted(task_quality.items())},
    }
    destination = args.manifest or args.cache_root / "cache_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
