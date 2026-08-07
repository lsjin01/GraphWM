"""Evaluate a fused episode against graph-level held-out annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graph_world_model.perception.graph_metrics import evaluate_graph_structure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.graph.read_text())
    annotations = json.loads(args.annotations.read_text())
    scene = payload.get("scene_graph", payload)
    result = {
        "format": "graph_world_model.unseen_graph_gt_eval.v1",
        "graph": str(args.graph),
        "annotations": str(args.annotations),
        "annotation_provenance": annotations.get("provenance", {}),
        "metrics": evaluate_graph_structure(scene, annotations),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["metrics"]["category_scores"], indent=2))
    print(f"overall_recall={result['metrics']['overall_recall']}")


if __name__ == "__main__":
    main()
