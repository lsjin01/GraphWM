"""Merge camera-sharded Grounding DINO + SAM2 episode caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graph_world_model.perception.cache_merge import merge_camera_caches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merged = merge_camera_caches([
        json.loads(path.read_text()) for path in args.input
    ])
    merged["provenance"]["camera_shard_files"] = [
        str(path) for path in args.input
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, separators=(",", ":")))
    print(
        f"wrote {args.output}: {len(merged['cameras'])} cameras, "
        f"{len(merged['graph']['persistent_nodes'])} nodes, "
        f"{merged['frame_count']} frames"
    )


if __name__ == "__main__":
    main()
