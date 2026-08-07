#!/usr/bin/env python3
"""Build an exact, deterministic episode subset of the Human300 RGB cache."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re

import cv2
import numpy as np
from robocasa.utils.dataset_registry import DATASET_SOUP_REGISTRY
from tqdm import tqdm


EPISODE = re.compile(r"episode_(\d+)\.mp4$")


def decode_rgb(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(path.as_posix())
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames).astype(np.uint8, copy=False)


def task_name(dataset: Path) -> str:
    if dataset.name != "lerobot":
        raise ValueError(f"unexpected dataset path: {dataset}")
    return dataset.parent.parent.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction-denominator", type=int, default=10)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    args = parser.parse_args()
    if args.fraction_denominator < 1:
        raise SystemExit("fraction denominator must be positive")
    if not 0 <= args.shard_id < args.num_shards:
        raise SystemExit("invalid shard id")

    datasets = []
    for item in DATASET_SOUP_REGISTRY["pretrain_human300"]:
        path = Path(item["path"])
        datasets.append(path if path.is_absolute() else args.dataset_base / path)

    selected = []
    for dataset in datasets:
        for video in (dataset / "videos").rglob("*.mp4"):
            match = EPISODE.search(video.name)
            if match and int(match.group(1)) % args.fraction_denominator == 0:
                selected.append((dataset, video))
    selected.sort(key=lambda item: item[1].as_posix())
    selected = selected[args.shard_id :: args.num_shards]

    written = skipped = total_bytes = 0
    for dataset, source in tqdm(selected, desc=f"cache shard {args.shard_id}"):
        relative = source.relative_to(dataset).with_suffix(".npy")
        target = args.output / task_name(dataset) / relative
        if target.is_file():
            skipped += 1
            total_bytes += target.stat().st_size
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        frames = decode_rgb(source)
        temporary = target.with_suffix(f".tmp-{os.getpid()}.npy")
        np.save(temporary, frames, allow_pickle=False)
        os.replace(temporary, target)
        written += 1
        total_bytes += target.stat().st_size
    print(
        f"selected={len(selected)} written={written} skipped={skipped} "
        f"bytes={total_bytes} output={args.output}"
    )


if __name__ == "__main__":
    main()
