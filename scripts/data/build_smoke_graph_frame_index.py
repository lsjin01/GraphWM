#!/usr/bin/env python3
"""Build an explicitly non-training frame index for graph wiring smoke tests.

Existing stage labels are retained. Episodes that only contain proprioception
receive a uniform stage partition so every cached graph state is exercised.
The output must never be used for benchmark training or evaluation.
"""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    kept = generated = 0
    for graph_path in sorted(args.graphs.glob("episode_*.npz")):
        label_path = args.labels / graph_path.name
        with np.load(graph_path, allow_pickle=False) as graph:
            num_stages = int(graph["scene_nodes"].shape[0])
        with np.load(label_path, allow_pickle=False) as label:
            num_frames = int(label["proprio"].shape[0])
            if "stage" in label.files:
                stage = np.asarray(label["stage"], dtype=np.int64)
                stage = np.clip(stage, 0, num_stages - 1)
                kept += 1
            else:
                stage = np.minimum(
                    np.arange(num_frames, dtype=np.int64) * num_stages
                    // max(num_frames, 1),
                    num_stages - 1,
                )
                generated += 1
        np.savez_compressed(args.output / graph_path.name, stage=stage)
    print(f"smoke index: retained={kept}, generated={generated}")


if __name__ == "__main__":
    main()
