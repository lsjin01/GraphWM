"""Create a compact GT task timeline for one successful simulator episode."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.task.gt_compact import build_compact_gt_task_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_compact_gt_task_episode(
        json.loads(args.input.read_text()), json.loads(args.annotation.read_text())
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.output}: {len(payload['task_graph']['nodes'])} task nodes")


if __name__ == "__main__":
    main()
