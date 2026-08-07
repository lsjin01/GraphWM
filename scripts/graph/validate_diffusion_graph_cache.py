#!/usr/bin/env python3
"""Fast structural validation before expensive Diffusion Policy training."""

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=514)
    args = parser.parse_args()
    paths = sorted(args.root.glob("episode_*.npz"))
    assert len(paths) == args.expected_episodes, (len(paths), args.expected_episodes)
    frames = 0
    for path in paths:
        with np.load(path) as data:
            nodes, adj = data["scene_nodes"], data["scene_adj"]
            assert nodes.ndim == 3 and nodes.shape[1:] == (8, 32), (path, nodes.shape)
            assert adj.shape == (len(nodes), 8, 8), (path, adj.shape)
            assert data["future_scene_nodes"].shape == nodes.shape
            assert data["future_scene_adj"].shape == adj.shape
            assert np.isfinite(nodes).all()
            assert np.allclose(adj, adj.transpose(0, 2, 1))
            frames += len(nodes)
    print(json.dumps({"status": "ok", "episodes": len(paths), "frames": frames,
                      "node_shape": [8, 32]}, indent=2))


if __name__ == "__main__":
    main()
