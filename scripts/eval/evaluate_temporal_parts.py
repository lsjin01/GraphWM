"""Evaluate temporal part promotion on an existing hierarchical probe."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from graph_world_model.perception.grounded_sam2 import discover_keyframe_tracklets


PARTS = {"button", "dispenser", "knob", "handle"}


def parent_normalized_bbox(bbox, parent):
    x1, y1, x2, y2 = parent
    width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return [
        round((bbox[0] - x1) / width, 4),
        round((bbox[1] - y1) / height, 4),
        round((bbox[2] - x1) / width, 4),
        round((bbox[3] - y1) / height, 4),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Probe JSON; repeat to evaluate uniform and adaptive frames together.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    by_camera = defaultdict(list)
    raw_parts = 0
    rows = [
        row
        for input_path in args.input
        for row in json.loads(input_path.read_text())["results"]
    ]
    for row in rows:
        parents = [
            item for item in row["detections"]
            if item["label"] == "coffee machine"
        ]
        detections = []
        for source in row["detections"]:
            item = dict(source)
            if item["label"] in PARTS:
                raw_parts += 1
                positive = item.get("semantic_verifier_scores", {}).get(
                    item["label"], 0.0
                )
                scores = item.get("semantic_verifier_scores", {})
                best_label = max(scores, key=scores.get) if scores else None
                occluded = (
                    item["label"] == "dispenser"
                    and item.get("semantic_status") != "clip_verified"
                    and best_label == "robot"
                    and item.get("score", 0.0) >= .28
                    and positive >= .02
                )
                threshold = .08 if item["label"] == "dispenser" else .18
                item["part_candidate_eligible"] = (
                    item.get("task_grounding_eligible", False)
                    or occluded
                    or (
                        item.get("semantic_status") == "clip_uncertain"
                        and positive >= threshold
                    )
                )
                item["part_candidate_reason"] = (
                    "possible_robot_occlusion"
                    if occluded else item.get(
                        "part_candidate_reason", item.get("semantic_status")
                    )
                )
                item["requires_temporal_confirmation"] = True
                if parents:
                    item["bbox_parent_norm"] = parent_normalized_bbox(
                        item["bbox_px"], parents[0]["bbox_px"]
                    )
            detections.append(item)
        by_camera[row["camera"]].append((row["frame"], detections))
    promoted, rejected = [], []
    for camera, rows in by_camera.items():
        accepted, denied = discover_keyframe_tracklets(rows)
        promoted.extend({**item, "camera": camera} for item in accepted)
        rejected.extend({**item, "camera": camera} for item in denied)
    promoted_parts = [item for item in promoted if item["label"] in PARTS]
    report = {
        "format": "graph_world_model.temporal_part_evaluation.v1",
        "source": [str(path) for path in args.input],
        "raw_part_proposals": raw_parts,
        "promoted_part_tracklets": len(promoted_parts),
        "proposal_reduction": round(
            1 - len(promoted_parts) / max(1, raw_parts), 4
        ),
        "metric_scope": {
            "proposal_reduction": "GT-free filtering ratio; not false-positive reduction",
            "semantic_precision_recall": "unavailable_without_box_annotations",
        },
        "promoted": promoted_parts,
        "rejected": [item for item in rejected if item["label"] in PARTS],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        key: report[key] for key in (
            "raw_part_proposals",
            "promoted_part_tracklets",
            "proposal_reduction",
        )
    }, indent=2))
    print([
        (
            item["camera"], item["label"], item["keyframe_support"],
            item.get("semantic_status"), item.get("temporal_clip_mean"),
        )
        for item in promoted_parts
    ])


if __name__ == "__main__":
    main()
