#!/usr/bin/env python3
"""Build an exact RGB uint8 frame cache for LeRobot MP4 files."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=None,
                        help="pilot: cache only this episode index")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    args = parser.parse_args()

    videos = sorted((args.dataset / "videos").rglob("*.mp4"))
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise SystemExit("require num_shards >= 1 and 0 <= shard_id < num_shards")
    videos = videos[args.shard_id :: args.num_shards]
    if args.episode is not None:
        name = f"episode_{args.episode:06d}.mp4"
        videos = [p for p in videos if p.name == name]
    if not videos:
        raise SystemExit("no matching MP4 files")

    total_bytes = 0
    for src in tqdm(videos, desc="decode cache"):
        dst = (args.output / src.relative_to(args.dataset)).with_suffix(".npy")
        if dst.exists() and not args.overwrite:
            total_bytes += dst.stat().st_size
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        frames = decode_rgb(src)
        tmp = dst.with_suffix(f".tmp-{os.getpid()}.npy")
        np.save(tmp, frames, allow_pickle=False)
        os.replace(tmp, dst)
        total_bytes += dst.stat().st_size
    print(f"cached={len(videos)} files bytes={total_bytes} output={args.output}")


if __name__ == "__main__":
    main()
