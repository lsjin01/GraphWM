#!/usr/bin/env python3
"""Aggregate paired shards and publish one success/failure video per model."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--viz-dir", type=Path, required=True)
    args = parser.parse_args()
    args.viz_dir.mkdir(parents=True, exist_ok=True)
    summary = {"protocol": "paired seeds 900000-900049, target split", "models": {}}
    for condition in ("baseline", "oracle_current"):
        rows = []
        candidates = []
        for shard in sorted((args.root / condition).glob("gpu*")):
            result_path = shard / "results.json"
            if result_path.exists():
                rows.extend(json.loads(result_path.read_text())["results"])
            candidates.extend(sorted((shard / "candidates").glob("*.mp4")))
        rows.sort(key=lambda row: row["seed"])
        successes = sum(bool(row["success"]) for row in rows)
        summary["models"][condition] = {
            "episodes": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows) if rows else None,
            "results": rows,
        }
        for outcome in ("success", "failure"):
            match = next((path for path in candidates if f"_{outcome}_" in path.name), None)
            if match:
                shutil.copy2(match, args.viz_dir / f"{condition}_{outcome}.mp4")
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: {x: y for x, y in v.items() if x != "results"} for k, v in summary["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
