"""Ground-truth metrics for open-vocabulary graph observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from .grounded_sam2 import box_iou


def record_key(record: dict) -> tuple[int, str, int]:
    return int(record["episode"]), str(record["camera"]), int(record["frame"])


def grounding_eligible(detection: dict) -> bool:
    """Whether a detection may become an observed task-scene graph entity."""
    return detection.get("task_grounding_eligible", True) is not False


def evaluate_grounded_detections(
    prediction_records: Iterable[dict],
    annotation_records: Iterable[dict],
    *,
    iou_threshold: float = .5,
    eligible_only: bool = True,
    target_labels: Iterable[str] | None = None,
) -> dict:
    """Greedily match same-label boxes and report micro/per-class metrics.

    Matching is scoped by episode, camera and frame. Predictions are processed
    by descending confidence, which makes duplicate detections false positives.
    """
    target_set = set(target_labels) if target_labels is not None else None
    predictions = defaultdict(list)
    annotations = defaultdict(list)
    for record in prediction_records:
        predictions[record_key(record)].extend(
            item for item in record.get("detections", [])
            if target_set is None or item["label"] in target_set
        )
    for record in annotation_records:
        annotations[record_key(record)].extend(
            item for item in record.get("objects", [])
            if target_set is None or item["label"] in target_set
        )

    labels = sorted({
        item["label"]
        for collection in (*predictions.values(), *annotations.values())
        for item in collection
    })
    counts = {label: {"tp": 0, "fp": 0, "fn": 0} for label in labels}
    keys = sorted(set(predictions) | set(annotations))
    for key in keys:
        ground_truth = annotations[key]
        matched = set()
        candidates = sorted(
            (
                item for item in predictions[key]
                if not eligible_only or grounding_eligible(item)
            ),
            key=lambda item: item.get("score", 0.0),
            reverse=True,
        )
        for prediction in candidates:
            label = prediction["label"]
            matches = [
                (box_iou(prediction["bbox_px"], target["bbox_px"]), index)
                for index, target in enumerate(ground_truth)
                if index not in matched and target["label"] == label
            ]
            best_iou, best_index = max(matches, default=(0.0, -1))
            if best_iou >= iou_threshold:
                counts[label]["tp"] += 1
                matched.add(best_index)
            else:
                counts[label]["fp"] += 1
        for index, target in enumerate(ground_truth):
            if index not in matched:
                counts[target["label"]]["fn"] += 1

    per_class = {
        label: {**value, **_derived_metrics(**value)}
        for label, value in counts.items()
    }
    totals = {
        field: sum(value[field] for value in counts.values())
        for field in ("tp", "fp", "fn")
    }
    return {
        "iou_threshold": iou_threshold,
        "eligible_only": eligible_only,
        "target_labels": sorted(target_set) if target_set is not None else None,
        "evaluated_frames": len(keys),
        "micro": {**totals, **_derived_metrics(**totals)},
        "per_class": per_class,
    }


def _derived_metrics(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }
