#!/usr/bin/env python3
"""Fail-fast coverage and alignment checks for GR00T oracle-current training."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.groot_oracle_graph import load_oracle_graph_frame


CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)
GRAPH_KEYS = (
    "oracle_scene_features", "oracle_scene_mask", "oracle_scene_edges",
    "oracle_task_features", "oracle_task_mask", "oracle_task_edges",
    "oracle_grounding",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--graph-cache-root", type=Path, required=True)
    parser.add_argument("--decoded-cache-root", type=Path, required=True)
    args = parser.parse_args()

    episodes = sorted(
        int(path.name.removeprefix("episode_"))
        for path in (args.dataset / "extras").glob("episode_*")
        if (path / "states.npz").exists()
    )
    errors: list[str] = []
    frame_total = 0
    graph_paths = []
    cache_paths = []
    for episode in episodes:
        stem = f"episode_{episode:06d}"
        graph_path = args.graph_root / f"{stem}.graph_gt.json.gz"
        cache_path = args.graph_cache_root / f"{stem}.npz"
        graph_paths.append(graph_path)
        cache_paths.append(cache_path)
        if not graph_path.exists():
            errors.append(f"missing graph GT: {graph_path}")
            continue
        if not cache_path.exists():
            errors.append(f"missing oracle cache: {cache_path}")
            continue
        with gzip.open(graph_path, "rt") as stream:
            graph = json.load(stream)
        count = len(graph["frames"])
        frame_total += count
        with np.load(cache_path, allow_pickle=False) as cache:
            if set(cache.files) != set(GRAPH_KEYS):
                errors.append(f"{stem}: cache keys differ: {cache.files}")
            for key in GRAPH_KEYS:
                if key in cache and len(cache[key]) != count:
                    errors.append(f"{stem}: {key} frames={len(cache[key])}, GT={count}")
        for camera in CAMERAS:
            rgb_path = (
                args.decoded_cache_root / "videos" / "chunk-000"
                / f"observation.images.{camera}" / f"{stem}.npy"
            )
            if not rgb_path.exists():
                errors.append(f"missing RGB cache: {rgb_path}")
            elif len(np.load(rgb_path, mmap_mode="r", allow_pickle=False)) != count:
                errors.append(f"{stem}: RGB/GT length mismatch for {camera}")

    expected = set(episodes)
    graph_ids = {
        int(path.name.removeprefix("episode_").split(".", 1)[0])
        for path in args.graph_root.glob("episode_*.graph_gt.json.gz")
    }
    cache_ids = {
        int(path.stem.removeprefix("episode_"))
        for path in args.graph_cache_root.glob("episode_*.npz")
    }
    if graph_ids != expected:
        errors.append(f"graph episode coverage differs: expected={len(expected)}, actual={len(graph_ids)}")
    if cache_ids != expected:
        errors.append(f"cache episode coverage differs: expected={len(expected)}, actual={len(cache_ids)}")

    # Byte-level tensor equivalence against source JSON on deterministic samples.
    sample_ids = sorted(set(episodes[:3] + episodes[-3:] + episodes[::max(1, len(episodes) // 7)]))
    for episode in sample_ids:
        graph_path = args.graph_root / f"episode_{episode:06d}.graph_gt.json.gz"
        cache_path = args.graph_cache_root / f"episode_{episode:06d}.npz"
        if not graph_path.exists() or not cache_path.exists():
            continue
        with gzip.open(graph_path, "rt") as stream:
            graph = json.load(stream)
        with np.load(cache_path, allow_pickle=False) as cache:
            for frame in sorted({0, len(graph["frames"]) // 2, len(graph["frames"]) - 1}):
                direct = load_oracle_graph_frame(graph, frame)
                for key in GRAPH_KEYS:
                    if not np.array_equal(cache[key][frame], direct[key]):
                        errors.append(f"episode {episode} frame {frame}: stale {key}")

    report = {
        "task": args.task,
        "episodes": len(episodes),
        "frames": frame_total,
        "graph_files": len(graph_ids),
        "cache_files": len(cache_ids),
        "sampled_tensor_episodes": len(sample_ids),
        "status": "PASS" if not errors else "FAIL",
        "errors": errors[:100],
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(f"oracle cache preflight failed with {len(errors)} errors")


if __name__ == "__main__":
    main()
