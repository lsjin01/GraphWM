"""Evaluate saved unseen detections against manually or automatically boxed GT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.detection_metrics import (  # noqa: E402
    evaluate_grounded_detections,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=.5)
    args = parser.parse_args()

    prediction_payload = json.loads(args.predictions.read_text())
    annotation_payload = json.loads(args.annotations.read_text())
    records = prediction_payload["camera_records"]
    annotations = annotation_payload["camera_records"]
    target_labels = annotation_payload.get("target_labels")
    graph_metrics = evaluate_grounded_detections(
        records, annotations, iou_threshold=args.iou_threshold, eligible_only=True,
        target_labels=target_labels,
    )
    detector_metrics = evaluate_grounded_detections(
        records, annotations, iou_threshold=args.iou_threshold, eligible_only=False,
        target_labels=target_labels,
    )
    output = {
        "format": "graph_world_model.detection_ground_truth_eval.v1",
        "predictions": str(args.predictions),
        "annotations": str(args.annotations),
        "annotation_provenance": annotation_payload.get("provenance", {}),
        "graph_grounding_metrics": graph_metrics,
        "raw_detector_metrics": detector_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2))
    print(json.dumps(output["graph_grounding_metrics"]["micro"], indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
