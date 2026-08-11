#!/usr/bin/env python3
"""Create resumable, sharded commands for RoboCasa simulator replay rendering."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    data_root = Path(os.environ.get("ROBOCASA_DATA_ROOT", "/dataset/robocasa365"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--robocasa-root",
        type=Path,
        default=Path(os.environ.get("ROBOCASA_ROOT", data_root / "code" / "robocasa")),
    )
    parser.add_argument("--backend", choices=("egl", "osmesa"), default="egl")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--video-stride", type=int, default=1)
    parser.add_argument(
        "--gt-only",
        action="store_true",
        help="Skip duplicate rendering and write lossless compressed simulator GT.",
    )
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    episodes = sorted(
        int(path.name.removeprefix("episode_"))
        for path in (args.dataset / "extras").glob("episode_*")
        if (path / "states.npz").exists() and (path / "model.xml.gz").exists()
    )
    episodes = [ep for index, ep in enumerate(episodes) if index % args.num_shards == args.shard_id]
    if args.limit is not None:
        episodes = episodes[: args.limit]

    script = root / "scripts" / "graph" / "replay_robocasa_episode.py"
    jobs = []
    for episode in episodes:
        stem = f"episode_{episode:06d}"
        gt_path = args.output_root / "sim_gt" / (
            f"{stem}.json.gz" if args.gt_only else f"{stem}.json"
        )
        video_path = args.output_root / "videos" / f"{stem}.mp4"
        argv = [
            args.python,
            str(script),
            "--dataset",
            str(args.dataset.resolve()),
            "--episode",
            str(episode),
            "--output",
            str(gt_path.resolve()),
            "--backend",
            "none" if args.gt_only else args.backend,
            "--width",
            str(args.width),
            "--height",
            str(args.height),
            "--video-stride",
            str(args.video_stride),
            "--robocasa-root",
            str(args.robocasa_root.resolve()),
        ]
        if not args.gt_only:
            argv[argv.index("--backend"):argv.index("--backend")] = [
                "--video",
                str(video_path.resolve()),
            ]
        jobs.append(
            {
                "episode": episode,
                "output": str(gt_path.resolve()),
                "video": None if args.gt_only else str(video_path.resolve()),
                "command": shlex.join(argv),
            }
        )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "dataset": str(args.dataset.resolve()),
        "backend": args.backend,
        "gt_only": args.gt_only,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "num_jobs": len(jobs),
        "jobs": jobs,
    }
    args.manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {len(jobs)} jobs to {args.manifest}")


if __name__ == "__main__":
    main()
