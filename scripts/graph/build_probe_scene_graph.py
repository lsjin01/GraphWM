"""Build a diagnostic fused scene graph from repeated open-vocabulary probes.

This bypasses SAM2 propagation but exercises the same temporal promotion,
parent association, singleton-part fusion, and task grounding used by the full
episode cache. It is useful for CPU-side quality checks before an expensive
GPU recache.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from graph_world_model.perception.entity_fusion import build_fused_scene
from graph_world_model.perception.grounded_sam2 import discover_keyframe_tracklets


PARTS = {"button", "dispenser", "knob", "handle"}


def prepare_part_candidates(detections: list[dict]) -> list[dict]:
    output = []
    for source in detections:
        item = dict(source)
        if item["label"] in PARTS:
            scores = item.get("semantic_verifier_scores", {})
            positive = scores.get(item["label"], 0.0)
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
        output.append(item)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, action="append", required=True)
    parser.add_argument(
        "--task-scene",
        type=Path,
        required=True,
        help="Existing task-scene JSON supplying the hierarchical task graph.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    probe_payloads = [json.loads(path.read_text()) for path in args.probe]
    task_payload = json.loads(args.task_scene.read_text())
    by_camera: dict[str, list[tuple[int, list[dict]]]] = defaultdict(list)
    for payload in probe_payloads:
        for row in payload["results"]:
            by_camera[row["camera"]].append(
                (row["frame"], prepare_part_candidates(row["detections"]))
            )

    persistent_nodes = []
    observation_frames: dict[str, set[int]] = {}
    counters = Counter()
    rejected = {}
    for camera, rows in by_camera.items():
        promoted, denied = discover_keyframe_tracklets(rows)
        rejected[camera] = denied
        for detection in promoted:
            counters[(camera, detection["label"])] += 1
            identifier = (
                f"probe/{camera}/{detection['label'].replace(' ', '_')}/"
                f"{counters[(camera, detection['label'])]:02d}"
            )
            persistent_nodes.append({
                "id": identifier,
                "type": "observed_object",
                "camera": camera,
                "label": detection["label"],
                "detector_score": detection["score"],
                "anchor_frame": detection["anchor_frame"],
                "anchor_bbox_px": detection["bbox_px"],
                "parent_anchor_bbox_px": detection.get("parent_bbox_px"),
                "bbox_parent_norm": detection.get("bbox_parent_norm"),
                "keyframe_support": detection["keyframe_support"],
                "task_grounding_eligible": detection.get(
                    "task_grounding_eligible", True
                ),
                "semantic_status": detection.get("semantic_status"),
                "temporal_clip_support": detection.get("temporal_clip_support"),
                "temporal_clip_mean": detection.get("temporal_clip_mean"),
                "source": "diagnostic_open_vocab_probe",
            })
            observation_frames[identifier] = set(
                detection["observed_keyframes"]
            )

    sampled_frames = sorted({
        frame for rows in by_camera.values() for frame, _ in rows
    })
    cache = {
        "graph": {
            "persistent_nodes": persistent_nodes,
            "frames": [{
                "frame": frame,
                "time_sec": frame / 20.0,
                "node_states": [{
                    "id": node["id"],
                    "visible": frame in observation_frames[node["id"]],
                    "confidence": node["detector_score"],
                    "bbox": node["anchor_bbox_px"],
                } for node in persistent_nodes],
                "edges": [],
            } for frame in sampled_frames],
        }
    }
    task_graph = task_payload.get("task_graph", {})
    scene = build_fused_scene(cache, task_graph)
    output = {
        "format": "graph_world_model.probe_fused_task_scene.v1",
        "episode": probe_payloads[0].get("episode"),
        "instruction": probe_payloads[0].get("instruction"),
        "scene_graph": scene,
        "task_graph": task_graph,
        "provenance": {
            "probes": [str(path) for path in args.probe],
            "sam2_tracking_used": False,
            "diagnostic_only": True,
            "rejected_tracklets": {
                camera: len(items) for camera, items in rejected.items()
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2))
    print(
        f"wrote {args.output}: {len(persistent_nodes)} observations, "
        f"{len(scene['nodes'])} fused nodes"
    )


if __name__ == "__main__":
    main()
