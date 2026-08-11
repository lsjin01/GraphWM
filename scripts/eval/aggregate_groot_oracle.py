#!/usr/bin/env python3
"""Aggregate sharded closed-loop GR00T oracle evaluation results."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--viz-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--expected-rollouts", type=int, default=50)
    parser.add_argument(
        "--models", nargs="+", default=("baseline", "oracle_current")
    )
    args = parser.parse_args()
    summary = {
        "task": args.task,
        "protocol": "paired unseen-seed target-split closed-loop rollouts",
        "models": {},
    }
    for condition in args.models:
        rows = []
        candidates = []
        for shard in sorted((args.root / condition).glob("gpu*")):
            result_path = shard / "results.json"
            if result_path.exists():
                rows.extend(json.loads(result_path.read_text())["results"])
            candidates.extend(sorted((shard / "candidates").glob("*.mp4")))
        rows.sort(key=lambda row: row["seed"])
        if len(rows) != args.expected_rollouts:
            raise RuntimeError(
                f"{condition}: expected {args.expected_rollouts} rollouts, found {len(rows)}"
            )
        if len({row["seed"] for row in rows}) != len(rows):
            raise RuntimeError(f"{condition}: duplicate evaluation seeds detected")
        successes = sum(bool(row["success"]) for row in rows)
        summary["models"][condition] = {
            "episodes": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows),
            "results": rows,
        }
        args.viz_dir.mkdir(parents=True, exist_ok=True)
        for outcome in ("success", "failure"):
            match = next(
                (path for path in candidates if f"_{outcome}_" in path.name), None
            )
            if match:
                shutil.copy2(
                    match, args.viz_dir / f"{condition}_{outcome}.mp4"
                )
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {
                condition: {
                    key: value
                    for key, value in metrics.items()
                    if key != "results"
                }
                for condition, metrics in summary["models"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
