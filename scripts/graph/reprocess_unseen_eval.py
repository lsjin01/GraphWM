"""Apply current semantic hierarchy policy to a saved detector evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.grounded_sam2 import (  # noqa: E402
    enforce_part_parent_hierarchy,
)


COLORS = {
    "coffee machine": (0, 210, 255),
    "cup": (40, 210, 60),
    "cabinet": (80, 200, 220),
    "button": (230, 70, 210),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text())
    tiles_by_episode = {}
    for record in payload["camera_records"]:
        record["detections"] = enforce_part_parent_hierarchy(record["detections"])
        record["labels"] = sorted({item["label"] for item in record["detections"]})
        camera = record["camera"]
        path = (
            args.video_root / f"observation.images.{camera}"
            / f"episode_{record['episode']:06d}.mp4"
        )
        capture = cv2.VideoCapture(str(path))
        capture.set(cv2.CAP_PROP_POS_FRAMES, record["frame"])
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(path)
        for detection in record["detections"]:
            x1, y1, x2, y2 = map(int, detection["bbox_px"])
            eligible = detection.get("task_grounding_eligible", True)
            color = COLORS.get(detection["label"], (180, 180, 180))
            if not eligible:
                color = (110, 110, 110)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            suffix = " ?" if detection.get("semantic_status", "").startswith(
                ("unassigned", "unverified")
            ) else ""
            cv2.putText(
                image, f'{detection["label"]}{suffix} {detection["score"]:.2f}',
                (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                .43, color, 2, cv2.LINE_AA,
            )
        cv2.putText(
            image,
            f"ep {record['episode']:03d} L{record['layout_id']} {camera.split('_')[-1]}",
            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55,
            (255, 255, 255), 2, cv2.LINE_AA,
        )
        tiles_by_episode.setdefault(record["episode"], []).append(image)

    critical = payload["task_critical_concepts"]
    per_episode = []
    for episode in sorted(tiles_by_episode):
        records = [
            item for item in payload["camera_records"]
            if item["episode"] == episode
        ]
        labels = sorted({
            detection["label"]
            for item in records for detection in item["detections"]
            if detection.get("task_grounding_eligible", True)
        })
        per_episode.append({
            "episode": episode,
            "layout_id": records[0]["layout_id"],
            "style_id": records[0]["style_id"],
            "groundable_labels": labels,
            "critical_coverage": {label: label in labels for label in critical},
            "critical_recall_proxy": round(
                sum(label in labels for label in critical) / len(critical), 3
            ),
            "orphan_part_count": sum(
                detection.get("semantic_status") == "unassigned_orphan_part"
                for item in records for detection in item["detections"]
            ),
            "unverified_part_count": sum(
                detection.get("task_grounding_eligible") is False
                for item in records for detection in item["detections"]
            ),
        })
    payload["episodes"] = per_episode
    payload["semantic_postprocess"] = {
        "policy": "task_part_requires_observed_parent",
        "orphan_part_policy": "preserve_unassigned_never_promote_to_parent",
        "uncertain_visual_suffix": "?",
    }
    payload["aggregate"] = {
        "episode_count": len(per_episode),
        "mean_critical_recall_proxy": round(
            sum(item["critical_recall_proxy"] for item in per_episode)
            / len(per_episode), 3
        ),
        "groundable_concept_episode_support": dict(Counter(
            label for item in per_episode for label in item["groundable_labels"]
        )),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    rows = [cv2.hconcat(tiles_by_episode[key]) for key in sorted(tiles_by_episode)]
    cv2.imwrite(str(args.contact_sheet), cv2.vconcat(rows))
    print(json.dumps(payload["episodes"], indent=2))
    print(f"wrote {args.output}")
    print(f"wrote {args.contact_sheet}")


if __name__ == "__main__":
    main()
