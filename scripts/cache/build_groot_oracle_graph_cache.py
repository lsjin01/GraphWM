#!/usr/bin/env python3
"""Build a compact frame-aligned cache for GR00T oracle graph conditioning."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from graph_world_model.groot_oracle_graph import load_oracle_graph_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.graph_root.glob("episode_*.graph_gt.json.gz"))
    if not paths:
        raise SystemExit(f"No graph GT files found in {args.graph_root}")
    total_frames = 0
    for path in tqdm(paths, desc="oracle graph cache"):
        output = args.output_root / path.name.replace(".graph_gt.json.gz", ".npz")
        if output.exists() and not args.overwrite:
            with np.load(output) as data:
                total_frames += int(data["oracle_scene_features"].shape[0])
            continue
        with gzip.open(path, "rt") as stream:
            graph = json.load(stream)
        encoded = [
            load_oracle_graph_frame(graph, frame_index)
            for frame_index in range(len(graph["frames"]))
        ]
        arrays = {
            key: np.stack([frame[key] for frame in encoded])
            for key in encoded[0]
        }
        np.savez_compressed(output, **arrays)
        total_frames += len(encoded)
    print(f"cached_episodes={len(paths)} cached_frames={total_frames} output={args.output_root}")


if __name__ == "__main__":
    main()
