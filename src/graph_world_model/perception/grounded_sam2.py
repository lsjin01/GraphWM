"""Open-vocabulary grounding and persistent-mask utilities for unseen scenes."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np


ROBOT_VOCABULARY = ("robot arm", "robot gripper")
AFFORDANCE_VOCABULARY = (
    "cabinet", "countertop", "sink", "rack", "button", "handle", "knob", "dispenser"
)
ALIASES = {"mug": "cup", "counter": "countertop", "gripper": "robot gripper"}
DETECTION_DESCRIPTIONS = {
    "cup": (
        "drinking mug with a handle",
        "ceramic coffee cup",
    ),
    "coffee machine": (
        "countertop espresso coffee maker appliance",
        "automatic coffee brewing machine",
    ),
    "coffee grinder": ("countertop electric coffee bean grinder",),
    "dispenser": (
        "coffee dispensing nozzle",
        "coffee outlet spout",
        "espresso machine brew head",
        "small coffee pouring nozzle",
    ),
    "button": ("small appliance push button", "control panel button"),
    "cabinet": ("kitchen storage cabinet",),
    "countertop": ("kitchen worktop counter surface",),
    "robot arm": ("articulated industrial robot arm",),
    "robot gripper": ("robot end effector gripper",),
}
MAX_AREA_FRACTION = {
    "button": 0.04,
    "knob": 0.05,
    "handle": 0.18,
    "dispenser": 0.30,
    "cup": 0.20,
}


def task_conditioned_vocabulary(
    instruction: str,
    task_graph: dict | None = None,
    extra_labels: Iterable[str] = (),
) -> list[str]:
    """Build detector queries without relying on simulator fixture identifiers."""
    labels = set(ROBOT_VOCABULARY)
    if task_graph:
        labels.update(
            grounding.strip().lower()
            for node in task_graph.get("nodes", [])
            for grounding in node.get("grounding", [])
        )
    text = instruction.lower()
    # This lexicon represents observable affordances, not simulator identities.
    for phrase in (*AFFORDANCE_VOCABULARY, "cup", "mug", "coffee machine", "coffee grinder"):
        if phrase in text:
            labels.add(phrase)
    labels.update(
        label.strip().lower().replace("-", " ") for label in extra_labels if label.strip()
    )
    labels = {ALIASES.get(label, label) for label in labels}
    return sorted(labels)


def canonical_label(raw_label: str, vocabulary: Sequence[str]) -> str:
    raw_words = set(re.findall(r"[a-z]+", raw_label.lower().replace("-", " ")))
    def contains(words: set[str], word: str) -> bool:
        return any(candidate.startswith(word) or word.startswith(candidate) for candidate in words)
    candidates = [
        label for label in vocabulary
        if all(contains(raw_words, word) for word in re.findall(r"[a-z]+", label.lower()))
    ]
    return max(candidates, key=len) if candidates else raw_label.strip().lower()


def detection_queries(
    vocabulary: Sequence[str],
    *,
    descriptive: bool = True,
) -> tuple[list[str], dict[str, str]]:
    """Expand graph labels into visually descriptive detector queries.

    Graph labels stay compact and stable. Detector prompts can be more specific
    and use several visual paraphrases without leaking simulator identities.
    """
    queries: list[str] = []
    query_to_label: dict[str, str] = {}
    for raw_label in vocabulary:
        label = ALIASES.get(raw_label.strip().lower(), raw_label.strip().lower())
        phrases = (
            (label, *DETECTION_DESCRIPTIONS.get(label, ()))
            if descriptive else (label,)
        )
        for phrase in phrases:
            if phrase not in query_to_label:
                queries.append(phrase)
                query_to_label[phrase] = label
    return queries, query_to_label


def canonical_detection_label(
    raw_label: str,
    queries: Sequence[str],
    query_to_label: dict[str, str],
) -> tuple[str, str]:
    """Map a model-returned descriptive phrase back to a graph label."""
    matched_query = canonical_label(raw_label, queries)
    if matched_query in query_to_label:
        return query_to_label[matched_query], matched_query

    raw_words = set(re.findall(r"[a-z]+", raw_label.lower()))
    generic_words = {
        "automatic", "coffee", "countertop", "electric", "kitchen",
        "small", "panel", "control",
    }
    ranked = []
    for query in queries:
        query_words = set(re.findall(r"[a-z]+", query.lower()))
        distinctive = query_words - generic_words
        overlap = raw_words & distinctive
        if overlap:
            ranked.append((
                len(overlap) / max(1, len(distinctive)),
                len(overlap),
                len(raw_words & query_words),
                query,
            ))
    if ranked:
        matched_query = max(ranked)[-1]
        return query_to_label[matched_query], matched_query
    return "unknown", raw_label.strip().lower()


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return intersection / max(1e-6, first_area + second_area - intersection)


def select_adaptive_keyframes(
    frames: Sequence[np.ndarray],
    stride: int,
    *,
    anchor_frame: int | None = None,
    max_motion_frames: int = 4,
) -> list[int]:
    """Combine uniform coverage with inexpensive visual-change keyframes.

    Uniform sampling is retained for reproducibility. Extra frames are selected
    at local peaks of consecutive-frame appearance change, which makes brief
    manipulation states and newly exposed appliance parts more likely to be
    observed without running the detector on every video frame.
    """
    if not frames:
        return []
    last = len(frames) - 1
    uniform = set(range(0, len(frames), max(1, stride)))
    uniform.add(last)
    if anchor_frame is not None:
        uniform.add(min(last, max(0, anchor_frame)))
    if max_motion_frames <= 0 or len(frames) < 2:
        return sorted(uniform)

    def thumbnail(frame: np.ndarray) -> np.ndarray:
        # NumPy-only area subsampling keeps this helper usable outside OpenCV.
        height, width = frame.shape[:2]
        ys = np.linspace(0, height - 1, min(48, height)).astype(int)
        xs = np.linspace(0, width - 1, min(48, width)).astype(int)
        small = frame[np.ix_(ys, xs)]
        return small.astype(np.float32).mean(axis=2)

    previous = thumbnail(frames[0])
    changes: list[tuple[float, int]] = []
    for index in range(1, len(frames)):
        current = thumbnail(frames[index])
        changes.append((float(np.mean(np.abs(current - previous))), index))
        previous = current

    minimum_gap = max(4, stride // 5)
    selected: list[int] = []
    for _, index in sorted(changes, key=lambda item: (-item[0], item[1])):
        # Startup/termination cuts are often decoder or reset transients rather
        # than useful manipulation states.
        if index < minimum_gap or last - index < minimum_gap:
            continue
        if index in uniform:
            continue
        if any(abs(index - existing) < minimum_gap for existing in selected):
            continue
        selected.append(index)
        if len(selected) >= max_motion_frames:
            break
    return sorted(uniform | set(selected))


def select_graph_detections(
    detections: Sequence[dict],
    maximum: int,
    *,
    critical_labels: Iterable[str] = ("button", "dispenser", "knob", "handle"),
) -> list[dict]:
    """Bound graph size while reserving space for task-critical affordances."""
    ranked = sorted(detections, key=lambda item: item["score"], reverse=True)
    if len(ranked) <= maximum:
        return ranked
    critical = set(critical_labels)
    selected: list[dict] = []

    # First keep the best instance of every observed semantic class.
    for label in dict.fromkeys(item["label"] for item in ranked):
        candidate = next(item for item in ranked if item["label"] == label)
        if len(selected) < maximum:
            selected.append(candidate)

    # Critical parts get a second instance before generic duplicates fill slots.
    for item in ranked:
        if (
            len(selected) < maximum
            and item["label"] in critical
            and item not in selected
        ):
            selected.append(item)
    for item in ranked:
        if len(selected) >= maximum:
            break
        if item not in selected:
            selected.append(item)
    return selected


def class_aware_nms(detections: Sequence[dict], threshold: float = 0.65) -> list[dict]:
    kept = []
    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        if any(
            detection["label"] == other["label"]
            and box_iou(detection["bbox_px"], other["bbox_px"]) >= threshold
            for other in kept
        ):
            continue
        kept.append(detection)
    return kept


def class_aware_box_fusion(
    detections: Sequence[dict], threshold: float = .4
) -> list[dict]:
    """Fuse overlapping paraphrase detections without discarding localization.

    Descriptive query expansion often returns several slightly shifted boxes
    for the same object. Score-weighted coordinates preserve their combined
    localization evidence and reduce duplicate graph nodes.
    """
    fused: list[dict] = []
    for detection in sorted(
        detections, key=lambda item: item["score"], reverse=True
    ):
        matches = [
            item for item in fused
            if item["label"] == detection["label"]
            and box_iou(item["bbox_px"], detection["bbox_px"]) >= threshold
        ]
        if not matches:
            fused.append({
                **detection,
                "fusion_count": 1,
                "_fusion_weight": float(detection["score"]),
            })
            continue
        target = max(
            matches,
            key=lambda item: box_iou(item["bbox_px"], detection["bbox_px"]),
        )
        old_weight = target["_fusion_weight"]
        new_weight = float(detection["score"])
        total = old_weight + new_weight
        target["bbox_px"] = [
            round((old * old_weight + new * new_weight) / total, 2)
            for old, new in zip(target["bbox_px"], detection["bbox_px"])
        ]
        target["_fusion_weight"] = total
        target["fusion_count"] += 1
        target["score"] = max(target["score"], detection["score"])
        target.setdefault("fused_queries", [target.get("matched_query")])
        if detection.get("matched_query") not in target["fused_queries"]:
            target["fused_queries"].append(detection.get("matched_query"))
    for item in fused:
        item.pop("_fusion_weight", None)
        if item.get("fused_queries") == [None]:
            item.pop("fused_queries")
    return fused


def detection_sanity_filter(
    detections: Sequence[dict], image_width: int, image_height: int
) -> list[dict]:
    """Reject implausible regions and mutually exclusive labels on the same region."""
    image_area = float(image_width * image_height)
    plausible = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_px"]
        area_fraction = max(0.0, x2 - x1) * max(0.0, y2 - y1) / image_area
        if area_fraction > MAX_AREA_FRACTION.get(detection["label"], 1.0):
            continue
        plausible.append({**detection, "area_fraction": round(area_fraction, 5)})

    kept = []
    for detection in sorted(plausible, key=lambda item: item["score"], reverse=True):
        x1, y1, x2, y2 = detection["bbox_px"]
        area = max(1.0, (x2 - x1) * (y2 - y1))
        conflict = False
        for other in kept:
            if detection["label"] == other["label"]:
                continue
            # These labels form a parent-part hierarchy and legitimately overlap.
            if {detection["label"], other["label"]} <= {
                "coffee machine", "dispenser", "button"
            }:
                continue
            ox1, oy1, ox2, oy2 = other["bbox_px"]
            other_area = max(1.0, (ox2 - ox1) * (oy2 - oy1))
            intersection = max(0.0, min(x2, ox2) - max(x1, ox1)) * max(
                0.0, min(y2, oy2) - max(y1, oy1)
            )
            # Near-identical large regions commonly arise when Grounding DINO
            # assigns several affordance words to the robot silhouette.
            if intersection / min(area, other_area) > 0.85 and min(
                area, other_area
            ) / max(area, other_area) > 0.55:
                conflict = True
                break
        if not conflict:
            kept.append(detection)
    return kept


def enforce_part_parent_hierarchy(detections: Sequence[dict]) -> list[dict]:
    """Prevent task-critical parts from becoming unsupported root entities.

    Grounding DINO can name either a whole appliance or an unrelated mug
    "dispenser". An orphan part is therefore retained as unassigned evidence,
    never promoted to a parent and never used for task grounding.
    """
    detections = [dict(item) for item in detections]
    machines = [
        item for item in detections if item["label"] == "coffee machine"
    ]
    orphan_dispensers = [
        item for item in detections if item["label"] == "dispenser"
        and not any(
            _part_inside_parent(item["bbox_px"], parent["bbox_px"])
            for parent in machines
        )
    ]
    output = []
    for item in detections:
        if item in orphan_dispensers:
            output.append({
                **item,
                "semantic_status": "unassigned_orphan_part",
                "task_grounding_eligible": False,
            })
            continue
        if item["label"] == "button" and machines and not any(
            _part_inside_parent(item["bbox_px"], parent["bbox_px"], expansion=.08)
            for parent in machines
        ):
            output.append({
                **item,
                "semantic_status": "unverified_part_outside_parent",
                "task_grounding_eligible": False,
            })
            continue
        if item["label"] in {"button", "dispenser"}:
            if item.get("task_grounding_eligible") is False:
                output.append(item)
                continue
            if not item.get("semantic_status", "").startswith("verified_part"):
                item["semantic_status"] = (
                    "verified_part" if machines else "unverified_part"
                )
            item["task_grounding_eligible"] = bool(machines)
        output.append(item)
    return class_aware_nms(output)


def _part_inside_parent(
    part: Sequence[float],
    parent: Sequence[float],
    expansion: float = .03,
) -> bool:
    px1, py1, px2, py2 = part
    x1, y1, x2, y2 = parent
    width, height = max(1.0, x2 - x1), max(1.0, y2 - y1)
    center_x, center_y = (px1 + px2) / 2, (py1 + py2) / 2
    return (
        x1 - width * expansion <= center_x <= x2 + width * expansion
        and y1 - height * expansion <= center_y <= y2 + height * expansion
        and (px2 - px1) * (py2 - py1) < width * height * .45
    )


def temporal_label_consensus(
    anchor_detections: Sequence[dict],
    keyframe_detections: Sequence[Sequence[dict]],
    minimum_support: int = 2,
) -> tuple[list[dict], list[dict]]:
    """Promote anchor proposals whose semantic label recurs across keyframes."""
    support = {}
    best_scores = {}
    for detections in keyframe_detections:
        for detection in detections:
            label = detection["label"]
            support[label] = support.get(label, 0) + 1
            best_scores[label] = max(best_scores.get(label, 0.0), detection["score"])
    promoted, rejected = [], []
    for detection in anchor_detections:
        enriched = {
            **detection,
            "keyframe_support": support.get(detection["label"], 0),
            "best_keyframe_score": round(best_scores.get(detection["label"], 0.0), 4),
        }
        (promoted if enriched["keyframe_support"] >= minimum_support else rejected).append(
            enriched
        )
    return promoted, rejected


def discover_keyframe_tracklets(
    keyframe_detections: Sequence[tuple[int, Sequence[dict]]],
    minimum_support: int = 2,
    minimum_iou: float = 0.10,
) -> tuple[list[dict], list[dict]]:
    """Discover persistent instances across keyframes, including late arrivals.

    Matching is class-aware and spatial, so two cups in the same view remain
    separate tracklets. Semantically verified task objects may enter on only
    one sampled keyframe; other proposals must recur.
    """
    def tracking_box(detection: dict) -> Sequence[float]:
        # Parts move substantially in image coordinates under an eye-in-hand
        # camera. Their coordinates inside the detected parent are much more
        # stable and require no simulator pose or calibration.
        return detection.get("bbox_parent_norm", detection["bbox_px"])

    tracklets: list[dict] = []
    pre_rejected: list[dict] = []
    for frame_index, detections in sorted(keyframe_detections, key=lambda item: item[0]):
        used: set[int] = set()
        for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
            if (
                detection["label"] in {"button", "dispenser", "knob", "handle"}
                and detection.get("part_candidate_eligible") is False
                and not detection.get("task_grounding_eligible", False)
            ):
                pre_rejected.append({
                    **detection,
                    "anchor_frame": frame_index,
                    "keyframe_support": 1,
                    "rejection_reason": "semantic_part_rejection",
                })
                continue
            candidates = [
                (index, tracklet)
                for index, tracklet in enumerate(tracklets)
                if index not in used
                and tracklet["label"] == detection["label"]
                and box_iou(
                    tracklet["last_tracking_box"], tracking_box(detection)
                ) >= minimum_iou
            ]
            if candidates:
                index, tracklet = max(
                    candidates,
                    key=lambda item: box_iou(
                        item[1]["last_tracking_box"], tracking_box(detection)
                    ),
                )
            else:
                index = len(tracklets)
                tracklet = {
                    "label": detection["label"],
                    "observations": [],
                    "last_bbox_px": detection["bbox_px"],
                    "last_tracking_box": tracking_box(detection),
                }
                tracklets.append(tracklet)
            tracklet["observations"].append((frame_index, detection))
            tracklet["last_bbox_px"] = detection["bbox_px"]
            tracklet["last_tracking_box"] = tracking_box(detection)
            used.add(index)

    promoted, rejected = [], pre_rejected
    for tracklet_index, tracklet in enumerate(tracklets, start=1):
        observations = tracklet["observations"]
        anchor_frame, best = max(
            observations,
            key=lambda item: (
                item[1].get("task_grounding_eligible", True),
                item[1]["score"],
            ),
        )
        support = len({frame for frame, _ in observations})
        enriched = {
            **best,
            "anchor_frame": anchor_frame,
            "keyframe_support": support,
            "best_keyframe_score": best["score"],
            "discovery_tracklet": tracklet_index,
            "observed_keyframes": [frame for frame, _ in observations],
            "track_observations": [
                {
                    "frame": frame,
                    "bbox_px": observation["bbox_px"],
                    "bbox_parent_norm": observation.get("bbox_parent_norm"),
                    "score": observation["score"],
                    "semantic_status": observation.get("semantic_status"),
                    "semantic_score": observation.get(
                        "semantic_verifier_scores", {}
                    ).get(tracklet["label"]),
                }
                for frame, observation in observations
            ],
        }
        temporal_part_scores = [
            observation.get("semantic_verifier_scores", {}).get(
                tracklet["label"], 0.0
            )
            for _, observation in observations
            if observation.get("part_candidate_eligible", False)
        ]
        occlusion_observations = [
            observation for _, observation in observations
            if observation.get("part_candidate_reason")
            == "possible_robot_occlusion"
        ]
        temporal_occlusion_verified = (
            tracklet["label"] == "dispenser"
            and support >= minimum_support
            and len(occlusion_observations) >= minimum_support
            and sum(
                item["score"] for item in occlusion_observations
            ) / len(occlusion_observations) >= .28
        )
        temporal_part_verified = (
            tracklet["label"] in {"button", "dispenser", "knob", "handle"}
            and support >= minimum_support
            and len(temporal_part_scores) >= minimum_support
            and max(temporal_part_scores) >= .25
            and sum(temporal_part_scores) / len(temporal_part_scores) >= .18
        )
        if (temporal_part_verified or temporal_occlusion_verified) and not enriched.get(
            "task_grounding_eligible", False
        ):
            enriched.update({
                "task_grounding_eligible": True,
                "semantic_status": (
                    "localized_part_temporal_robot_occlusion"
                    if temporal_occlusion_verified
                    else "verified_part_temporal_clip"
                ),
                "grounding_modality": (
                    "detector_temporal_occlusion_affordance"
                    if temporal_occlusion_verified
                    else "clip_temporal_semantics"
                ),
                "temporal_clip_support": len(temporal_part_scores),
                "temporal_clip_mean": round(
                    sum(temporal_part_scores) / len(temporal_part_scores), 4
                ),
                "temporal_clip_max": round(
                    max(temporal_part_scores, default=0.0), 4
                ),
                "temporal_occlusion_support": len(occlusion_observations),
            })
        is_verified = (
            best.get("task_grounding_eligible", True)
            and best.get("semantic_status") in {
                "verified", "verified_part", "clip_verified"
            }
            and not best.get("requires_temporal_confirmation", False)
        )
        is_part_candidate = tracklet["label"] in {
            "button", "dispenser", "knob", "handle",
        }
        should_promote = (
            (
                temporal_part_verified
                or temporal_occlusion_verified
                or is_verified
                or (
                    support >= minimum_support
                    and enriched.get("task_grounding_eligible", False)
                )
            )
            if is_part_candidate
            else support >= minimum_support or is_verified
        )
        (promoted if should_promote else rejected).append(enriched)
    return promoted, rejected


def cross_model_consensus(
    first: Sequence[dict],
    second: Sequence[dict],
    minimum_iou: float = 0.15,
    singleton_labels: Iterable[str] = ("cabinet",),
    singleton_score: float = 0.40,
    temporal_singleton_labels: Iterable[str] = (
        "button", "dispenser", "knob", "handle",
    ),
    temporal_singleton_score: float = 0.18,
) -> tuple[list[dict], list[dict]]:
    """Fuse detectors while preserving weak part evidence for temporal checks.

    Small appliance parts frequently appear in only one detector. Such proposals
    are not trusted immediately: they enter keyframe tracklet discovery with an
    explicit temporal-confirmation requirement.
    """
    singleton_labels = set(singleton_labels)
    temporal_singleton_labels = set(temporal_singleton_labels)

    def family(label: str) -> str:
        return "robot" if label in {"robot", "robot arm", "robot gripper"} else label

    promoted, rejected = [], []
    for detection in first:
        matches = [
            other for other in second
            if family(detection["label"]) == family(other["label"])
            and box_iou(detection["bbox_px"], other["bbox_px"]) >= minimum_iou
        ]
        if matches:
            match = max(matches, key=lambda item: item["score"])
            pair = (detection, match)
            if detection["label"] in temporal_singleton_labels:
                eligible = [
                    item for item in pair
                    if item.get("task_grounding_eligible", False)
                    or item.get("part_candidate_eligible", False)
                ]
                if not eligible:
                    rejected.append(detection)
                    continue
                chosen = max(eligible, key=lambda item: item["score"])
            else:
                chosen = max(pair, key=lambda item: item["score"])
            promoted.append({
                **chosen,
                "ensemble_support": 2,
                "ensemble_scores": [detection["score"], match["score"]],
            })
        elif (
            detection["label"] in singleton_labels
            and detection["score"] >= singleton_score
        ):
            promoted.append({
                **detection,
                "ensemble_support": 1,
                "ensemble_scores": [detection["score"]],
            })
        elif (
            detection["label"] in temporal_singleton_labels
            and (
                detection.get("task_grounding_eligible", False)
                or detection.get("part_candidate_eligible", False)
            )
            and detection["score"] >= temporal_singleton_score
        ):
            promoted.append({
                **detection,
                "ensemble_support": 1,
                "ensemble_scores": [detection["score"]],
                "requires_temporal_confirmation": True,
            })
        else:
            rejected.append(detection)
    for detection in second:
        if (
            detection["label"] in singleton_labels
            and detection["score"] >= singleton_score
            and not any(
                item["label"] == detection["label"]
                and box_iou(item["bbox_px"], detection["bbox_px"]) >= minimum_iou
                for item in promoted
            )
        ):
            promoted.append({
                **detection,
                "ensemble_support": 1,
                "ensemble_scores": [detection["score"]],
            })
        elif (
            detection["label"] in temporal_singleton_labels
            and (
                detection.get("task_grounding_eligible", False)
                or detection.get("part_candidate_eligible", False)
            )
            and detection["score"] >= temporal_singleton_score
            and not any(
                item["label"] == detection["label"]
                and box_iou(item["bbox_px"], detection["bbox_px"]) >= minimum_iou
                for item in promoted
            )
        ):
            promoted.append({
                **detection,
                "ensemble_support": 1,
                "ensemble_scores": [detection["score"]],
                "requires_temporal_confirmation": True,
            })
    return class_aware_nms(promoted), rejected


def mask_state(mask_logits, width: int, height: int, threshold: float = 0.0) -> dict:
    """Convert a SAM2 mask to compact graph state and reject empty hallucinations."""
    if hasattr(mask_logits, "detach"):
        logits = mask_logits.detach().float().cpu().numpy()
    else:
        logits = np.asarray(mask_logits, dtype=np.float32)
    logits = np.squeeze(logits)
    foreground = logits > threshold
    ys, xs = np.where(foreground)
    if not len(xs):
        return {"visible": False, "bbox": None, "mask_area": 0.0, "confidence": 0.0}
    bbox = [
        round(float(xs.min() / width), 5),
        round(float(ys.min() / height), 5),
        round(float((xs.max() + 1) / width), 5),
        round(float((ys.max() + 1) / height), 5),
    ]
    foreground_logits = logits[foreground]
    confidence = float(1.0 / (1.0 + np.exp(-np.clip(foreground_logits.mean(), -20, 20))))
    return {
        "visible": True,
        "bbox": bbox,
        "mask_area": round(float(foreground.mean()), 6),
        "confidence": round(confidence, 4),
    }
