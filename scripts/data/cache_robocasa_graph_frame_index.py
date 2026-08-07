#!/usr/bin/env python3
"""Map every RoboCasa frame to the exact hierarchical graph stage."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


COLUMNS = ("annotation.human.subtask", "annotation.human.subtask_name",
           "annotation.human.subtask_stage", "subtask_idx")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tasks-file", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    selected = None
    if args.tasks_file:
        selected = set(args.tasks_file.read_text().splitlines())

    datasets = sorted(path for path in args.data_root.rglob("lerobot")
                      if (path / "data").is_dir())
    items = []
    for dataset in datasets:
        task = dataset.parent.parent.name
        if selected is not None and task not in selected:
            continue
        for path in sorted((dataset / "data").rglob("episode_*.parquet")):
            items.append((task, path))
    items = [x for i, x in enumerate(items)
             if i % args.num_shards == args.shard_index]

    episodes = frames = 0
    for task, parquet in items:
        episode = int(parquet.stem.rsplit("_", 1)[1])
        graph_path = args.graph_root / task / f"episode_{episode:06d}.npz"
        if not graph_path.is_file():
            raise FileNotFoundError(graph_path)
        schema = set(pq.read_schema(parquet).names)
        available = [name for name in COLUMNS if name in schema]
        if len(available) == len(COLUMNS):
            table = pq.read_table(parquet, columns=available)
            tuples = list(zip(*(table[name].to_pylist() for name in available)))
        else:
            # Human300 has no temporal subtask GT: every frame maps to the one
            # static instruction-conditioned graph state.
            table = pq.read_table(parquet, columns=["frame_index"])
            tuples = [(0,)] * len(table)
        stage = np.empty(len(tuples), dtype=np.uint8)
        previous = None
        stage_id = -1
        for frame, values in enumerate(tuples):
            if values != previous:
                stage_id += 1
                previous = values
            stage[frame] = stage_id
        with np.load(graph_path, allow_pickle=False) as graph:
            expected = int(graph["scene_nodes"].shape[0])
        if stage_id + 1 != expected:
            raise ValueError(f"stage mismatch {task}/{episode}: {stage_id + 1} != {expected}")
        output = args.output_root / task / f"episode_{episode:06d}.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, stage=stage)
        episodes += 1
        frames += len(stage)
    print(f"shard {args.shard_index}: {episodes} episodes / {frames} frames")


if __name__ == "__main__":
    main()
