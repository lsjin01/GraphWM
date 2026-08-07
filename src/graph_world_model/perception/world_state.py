"""Infer task-conditioned, ternary world-state predicates from fused tracks."""

from __future__ import annotations

from collections import defaultdict
import math
import re

from .entity_fusion import concept


PREDICATE_PATTERN = re.compile(r"([a-z_]+)\(([^)]*)\)")


def task_predicate_queries(task_graph: dict) -> list[tuple[str, tuple[str, ...]]]:
    queries = set()
    for node in task_graph.get("nodes", []):
        for expression in (*node.get("preconditions", []), *node.get("effects", [])):
            match = PREDICATE_PATTERN.fullmatch(expression.strip())
            if match:
                queries.add((
                    match.group(1),
                    tuple(item.strip() for item in match.group(2).split(",")),
                ))
        for grounding in node.get("grounding", []):
            queries.add(("visible", (grounding,)))
    return sorted(queries)


def _bbox_gap(first, second) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    dx = max(ax1 - bx2, bx1 - ax2, 0.0)
    dy = max(ay1 - by2, by1 - ay2, 0.0)
    return math.hypot(dx, dy)


def _inside(first, second, margin=.02) -> bool:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    center = ((ax1 + ax2) / 2, (ay1 + ay2) / 2)
    return (
        bx1 - margin <= center[0] <= bx2 + margin
        and by1 - margin <= center[1] <= by2 + margin
    )


def _vertical_alignment(obj, target, horizontal_tolerance=.10) -> tuple[bool, float]:
    """Return positive image-plane evidence that obj is below target."""
    ox1, oy1, ox2, _ = obj
    tx1, ty1, tx2, ty2 = target
    object_x = (ox1 + ox2) / 2
    target_x = (tx1 + tx2) / 2
    horizontal_gap = abs(object_x - target_x)
    below = oy1 >= (ty1 + ty2) / 2
    return below and horizontal_gap <= horizontal_tolerance, horizontal_gap


def _same_view_pairs(first: list[dict], second: list[dict]):
    return [
        (left, right)
        for left in first for right in second
        if left["camera"] == right["camera"]
        and left.get("bbox") is not None and right.get("bbox") is not None
    ]


def infer_world_state_frame(
    frame: dict,
    scene_graph: dict,
    queries: list[tuple[str, tuple[str, ...]]],
    near_threshold: float = .12,
) -> list[dict]:
    states = {item["id"]: item for item in frame["entity_states"]}
    control = frame.get("control_state", {})
    concepts = scene_graph["concept_index"]
    node_by_id = {item["id"]: item for item in scene_graph["nodes"]}

    def candidates(raw_label):
        return concepts.get(concept(raw_label), [])

    def observations(raw_label):
        return [
            observation
            for identifier in candidates(raw_label)
            for observation in states.get(identifier, {}).get("observation_states", [])
        ]

    results = []
    for predicate, arguments in queries:
        ids = [identifier for argument in arguments for identifier in candidates(argument)]
        evidence = []
        truth, confidence, reason = "unknown", 0.0, "not visually identifiable"
        if predicate == "visible" and len(arguments) == 1:
            visible = [
                states[identifier] for identifier in candidates(arguments[0])
                if states.get(identifier, {}).get("visible")
            ]
            if visible:
                truth = "true"
                confidence = max(item["confidence"] for item in visible)
                evidence = [item["id"] for item in visible]
                reason = "at least one fused track is visible"
            elif candidates(arguments[0]) and all(
                node_by_id[identifier].get("evidence_count", 0) == 0
                for identifier in candidates(arguments[0])
            ):
                reason = "task hypothesis has no visual evidence"
            elif candidates(arguments[0]):
                truth, confidence = "false", .7
                reason = "known entity has no visible camera evidence"
        elif predicate == "reachable" and len(arguments) == 1:
            left, right = observations(arguments[0]), observations("robot")
            pairs = _same_view_pairs(left, right)
            if pairs:
                gaps = [(_bbox_gap(a["bbox"], b["bbox"]), a, b) for a, b in pairs]
                gap, first, second = min(gaps, key=lambda item: item[0])
                evidence = [first["id"], second["id"]]
                if gap <= near_threshold:
                    truth = "true"
                    confidence = min(first["confidence"], second["confidence"]) * .65
                else:
                    # Projection distance cannot prove physical unreachability.
                    truth, confidence = "unknown", 0.0
                reason = (
                    f"robot-to-target same-view bbox gap={gap:.3f}; "
                    "positive proximity is usable, separation is not negative proof"
                )
            else:
                reason = "robot and target lack simultaneous same-camera evidence"
        elif predicate in {"near", "reachable", "held_by"} and len(arguments) == 2:
            left, right = observations(arguments[0]), observations(arguments[1])
            pairs = _same_view_pairs(left, right)
            if pairs:
                gaps = [(_bbox_gap(a["bbox"], b["bbox"]), a, b) for a, b in pairs]
                gap, first, second = min(gaps, key=lambda item: item[0])
                evidence = [first["id"], second["id"]]
                if gap <= near_threshold:
                    truth = "true"
                    proximity = max(0.0, 1.0 - gap / near_threshold)
                    confidence = min(first["confidence"], second["confidence"]) * (
                        .65 + .35 * proximity
                    )
                    reason = f"same-view normalized bbox gap={gap:.3f}"
                elif predicate == "near":
                    truth, confidence = "false", .55
                    reason = f"same-view normalized bbox gap={gap:.3f}"
                else:
                    # held_by/reachable need contact, depth, or robot state before
                    # spatial separation can be interpreted as a negative.
                    truth, confidence = "unknown", 0.0
                    reason = (
                        f"same-view normalized bbox gap={gap:.3f}; "
                        "2-D separation is not negative physical evidence"
                    )
                if predicate == "held_by":
                    # 2-D contact supports a hypothesis, not definitive grasp.
                    phase = control.get("gripper_phase")
                    if phase == "opening":
                        truth, confidence = "unknown", 0.0
                        reason += "; opening command contradicts stable grasp"
                    elif phase in {"closing", "holding"}:
                        confidence = min(1.0, confidence * .9)
                        reason += f"; {phase} gripper command supports grasp"
                    else:
                        confidence *= .72
                        reason += "; contact-only held_by hypothesis"
            else:
                reason = "no simultaneous same-camera evidence"
        elif predicate in {"inside", "under_dispenser", "aligned"} and len(arguments) == 2:
            left, right = observations(arguments[0]), observations(arguments[1])
            pairs = _same_view_pairs(left, right)
            if pairs and predicate == "inside":
                matches = [(a, b) for a, b in pairs if _inside(a["bbox"], b["bbox"])]
                if matches:
                    truth = "true"
                    first, second = max(
                        matches, key=lambda pair: min(pair[0]["confidence"], pair[1]["confidence"])
                    )
                    confidence = min(first["confidence"], second["confidence"]) * .8
                    evidence = [first["id"], second["id"]]
                    reason = "object center lies within container bbox in one view"
                else:
                    truth, confidence = "false", .55
                    reason = "same-view containment test failed"
            elif pairs and predicate in {"under_dispenser", "aligned"}:
                matches = [
                    (a, b, horizontal_gap)
                    for a, b in pairs
                    if (
                        aligned := _vertical_alignment(a["bbox"], b["bbox"])
                    )[0]
                    for horizontal_gap in [aligned[1]]
                ]
                if matches:
                    first, second, horizontal_gap = max(
                        matches,
                        key=lambda item: min(
                            item[0]["confidence"], item[1]["confidence"]
                        ),
                    )
                    truth = "true"
                    confidence = min(first["confidence"], second["confidence"]) * .7
                    evidence = [first["id"], second["id"]]
                    reason = (
                        "same-view object lies vertically below target; "
                        f"horizontal center gap={horizontal_gap:.3f}"
                    )
                else:
                    reason = (
                        "same-view geometry lacks positive vertical-alignment evidence"
                    )
            elif not pairs:
                reason = "required part lacks simultaneous visual evidence"
            else:
                reason = "2-D boxes cannot prove metric alignment"
        elif predicate == "released" and len(arguments) == 1:
            left, right = observations(arguments[0]), observations("robot")
            pairs = _same_view_pairs(left, right)
            near_pairs = [
                (a, b) for a, b in pairs
                if _bbox_gap(a["bbox"], b["bbox"]) <= near_threshold
            ]
            if control.get("gripper_phase") == "opening" and near_pairs:
                first, second = max(
                    near_pairs,
                    key=lambda pair: min(
                        pair[0]["confidence"], pair[1]["confidence"]
                    ),
                )
                truth = "true"
                confidence = min(first["confidence"], second["confidence"]) * .65
                evidence = [first["id"], second["id"]]
                reason = "opening gripper command while target is near end effector"
            else:
                reason = "release lacks joint opening-command and visual proximity evidence"
        elif predicate == "pressed" and len(arguments) == 1:
            left, right = observations(arguments[0]), observations("robot")
            pairs = _same_view_pairs(left, right)
            contacts = [
                (a, b) for a, b in pairs
                if _bbox_gap(a["bbox"], b["bbox"]) <= .04
            ]
            if contacts and control.get("arm_motion_norm", 0.0) >= .05:
                first, second = max(
                    contacts,
                    key=lambda pair: min(
                        pair[0]["confidence"], pair[1]["confidence"]
                    ),
                )
                truth = "true"
                confidence = min(first["confidence"], second["confidence"]) * .55
                evidence = [first["id"], second["id"]]
                reason = "robot-button visual contact coincides with commanded arm motion"
            else:
                reason = "button press lacks joint contact and controller-motion evidence"
        results.append({
            "predicate": predicate,
            "arguments": list(arguments),
            "entity_candidates": ids,
            "truth": truth,
            "confidence": round(float(confidence), 4),
            "evidence_ids": evidence,
            "reason": reason,
            "source": (
                "task_conditioned_visual+control_inference"
                if control else "task_conditioned_visual_inference"
            ),
        })
    return results


def add_temporal_world_states(payload: dict) -> dict:
    queries = task_predicate_queries(payload["task_graph"])
    for frame in payload["frames"]:
        frame["world_state"] = infer_world_state_frame(
            frame, payload["scene_graph"], queries
        )
    _apply_hysteresis(payload["frames"])
    payload["world_state_contract"] = {
        "logic": "ternary",
        "truth_values": ["true", "false", "unknown"],
        "queries": [
            {"predicate": predicate, "arguments": list(arguments)}
            for predicate, arguments in queries
        ],
        "safety": (
            "unknown is preserved when 2-D observation cannot prove contact, "
            "metric alignment, action completion, or an unobserved part"
        ),
    }
    from graph_world_model.task.progress import add_temporal_task_progress
    add_temporal_task_progress(payload)
    return payload


def _apply_hysteresis(frames: list[dict], minimum_persistence: int = 5) -> None:
    """Debounce visual true/false transitions while propagating unknown safely."""
    stable, pending, counts = {}, {}, defaultdict(int)
    for frame in frames:
        for state in frame["world_state"]:
            key = (state["predicate"], tuple(state["arguments"]))
            raw = state["truth"]
            state["raw_truth"] = raw
            if raw == "unknown":
                stable[key] = "unknown"
                pending.pop(key, None)
                counts[key] = 0
            elif key not in stable:
                # Fragile physical predicates must accumulate evidence before
                # becoming true; visibility and simple geometry can initialize.
                if state["predicate"] in {"held_by", "reachable"}:
                    stable[key] = "unknown"
                    pending[key] = raw
                    counts[key] = 1
                else:
                    stable[key] = raw
            elif raw == stable[key]:
                pending.pop(key, None)
                counts[key] = 0
            else:
                if pending.get(key) != raw:
                    pending[key] = raw
                    counts[key] = 1
                else:
                    counts[key] += 1
                if counts[key] >= minimum_persistence:
                    stable[key] = raw
                    pending.pop(key, None)
                    counts[key] = 0
            state["truth"] = stable[key]
            state["temporal_stability"] = {
                "minimum_persistence": minimum_persistence,
                "pending_truth": pending.get(key),
                "pending_count": counts[key],
            }
