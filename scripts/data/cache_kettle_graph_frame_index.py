#!/usr/bin/env python3
"""Align every KettleBoiling VLA frame with its hierarchical graph stage."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    parquet_paths = sorted(args.dataset_root.rglob("episode_*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"no episode parquet under {args.dataset_root}")

    written = 0
    frames = 0
    for parquet_path in parquet_paths:
        episode = int(parquet_path.stem.rsplit("_", 1)[1])
        graph_path = args.graph_root / f"episode_{episode:06d}.npz"
        if not graph_path.is_file():
            raise FileNotFoundError(graph_path)
        table = pd.read_parquet(parquet_path, columns=["frame_index", "subtask_idx"])
        frame_index = table["frame_index"].to_numpy(dtype=np.int64)
        if not np.array_equal(frame_index, np.arange(len(frame_index))):
            raise ValueError(f"non-contiguous frame_index: {parquet_path}")
        stage = table["subtask_idx"].to_numpy(dtype=np.int64)
        with np.load(graph_path) as graph:
            stage_count = int(graph["scene_nodes"].shape[0])
        if stage.min(initial=0) < 0 or stage.max(initial=0) >= stage_count:
            raise ValueError(
                f"stage outside [0,{stage_count}): {parquet_path} "
                f"range={stage.min()}..{stage.max()}"
            )
        target = args.output_root / f"episode_{episode:06d}.npz"
        np.savez_compressed(target, stage=stage.astype(np.uint8))
        written += 1
        frames += len(stage)

    print(f"wrote {written} episodes / {frames} frames to {args.output_root}")


if __name__ == "__main__":
    main()
