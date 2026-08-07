#!/usr/bin/env python3
"""Fill the proprio-only portion needed by the large graph utility test."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=514)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("ROBOCASA_DATA_ROOT", "/dataset/robocasa365")),
    )
    args = parser.parse_args()
    dataset = (
        args.data_root
        / "raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot"
    )
    output = args.data_root / "gt_labels_v2/PrepareCoffee"
    output.mkdir(parents=True, exist_ok=True)
    for episode in range(args.episodes):
        target = output / f"episode_{episode:06d}.npz"
        if target.exists():
            continue
        table = pq.read_table(
            dataset / "data/chunk-000" / f"episode_{episode:06d}.parquet",
            columns=["observation.state"],
        )
        proprio = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        np.savez_compressed(target, proprio=proprio)
    print(f"proprio files: {len(list(output.glob('episode_*.npz')))}")


if __name__ == "__main__":
    main()
