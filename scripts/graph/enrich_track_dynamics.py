"""Add visual motion/interaction scores to an existing observation cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.track_dynamics import add_track_dynamics  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = add_track_dynamics(json.loads(args.input.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")))
    ranked = sorted(
        payload["graph"]["persistent_nodes"],
        key=lambda item: item["task_relevance_score"],
        reverse=True,
    )
    for node in ranked:
        dynamics = node["track_dynamics"]
        print(
            f'{node["label"]:16s} {node["camera"]:28s} '
            f'relevance={node["task_relevance_score"]:.3f} '
            f'motion={dynamics["motion_score"]:.3f} '
            f'interaction={dynamics["interaction_score"]:.3f}'
        )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
