"""Fuse an observation cache with a hierarchical task graph."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.entity_fusion import build_fused_scene  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--task-graph", type=Path,
        help="Optional during instruction-first scene bootstrap.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache = json.loads(args.cache.read_text())
    task_payload = (
        json.loads(args.task_graph.read_text()) if args.task_graph
        else {"task_graph": {"nodes": [], "edges": []}}
    )
    task_graph = task_payload.get("task_graph", task_payload)
    fused = build_fused_scene(cache, task_graph or None)
    output = {
        "format": "graph_world_model.fused_task_scene_episode.v1",
        "episode": cache["episode"],
        "instruction": cache["instruction"],
        "frame_count": cache["frame_count"],
        "fps": cache["fps"],
        "scene_graph": {
            key: value for key, value in fused.items() if key != "frames"
        },
        "task_graph": task_graph,
        "frames": fused["frames"],
        "provenance": {
            "observation_cache": str(args.cache),
            "task_graph": str(args.task_graph) if args.task_graph else None,
            "bootstrap_scene_only": args.task_graph is None,
            "simulator_identifiers_used_for_scene_identity": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")))
    print(
        f"wrote {args.output}: "
        f"{sum(node['kind'] == 'entity' for node in fused['nodes'])} entities, "
        f"{sum(node['kind'] == 'part' for node in fused['nodes'])} parts, "
        f"{len(fused['grounding_edges'])} task grounding edges"
    )


if __name__ == "__main__":
    main()
