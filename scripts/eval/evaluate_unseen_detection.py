"""Evaluate task-conditioned open-vocabulary detections across unseen layouts."""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import cv2
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)
TASK_CRITICAL = ("cup", "cabinet", "coffee machine", "button")


def load_helper():
    path = Path(__file__).with_name("cache_grounded_sam2_episode.py")
    spec = importlib.util.spec_from_file_location("cache_grounded_sam2_episode", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def read_frame(path: Path, fraction: float):
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    index = max(0, min(count - 1, round((count - 1) * fraction)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, bgr = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"could not read frame {index}: {path}")
    return bgr, index, count


def draw_detections(image, detections):
    palette = (
        (35, 205, 75), (225, 110, 45), (40, 170, 230),
        (210, 80, 190), (75, 210, 210),
    )
    output = image.copy()
    for index, detection in enumerate(detections):
        eligible = detection.get("task_grounding_eligible", True)
        color = palette[index % len(palette)] if eligible else (145, 145, 145)
        x1, y1, x2, y2 = map(int, detection["bbox_px"])
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2 if eligible else 1)
        status = detection.get("semantic_status", "")
        marker = {
            "clip_verified": "V",
            "clip_uncertain": "?",
            "clip_rejected": "X",
            "clip_resolved_unknown": "R",
            "clip_unresolved_unknown": "X",
        }.get(status, "")
        text = f'{detection["label"]}{marker} {detection["score"]:.2f}'
        cv2.putText(
            output, text, (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2, cv2.LINE_AA,
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--extras-root", type=Path, required=True)
    parser.add_argument("--task-graph", type=Path, required=True)
    parser.add_argument("--episode", type=int, action="append", required=True)
    parser.add_argument(
        "--camera", action="append", choices=CAMERAS,
        help="Evaluate selected cameras; defaults to all three.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contact-sheet", type=Path, required=True)
    parser.add_argument("--frame-fraction", type=float, default=.4)
    parser.add_argument("--score-threshold", type=float, default=.32)
    parser.add_argument("--text-threshold", type=float, default=.25)
    parser.add_argument(
        "--query-mode", choices=("bare", "descriptive"), default="descriptive"
    )
    parser.add_argument(
        "--semantic-verifier", default="openai/clip-vit-base-patch32"
    )
    parser.add_argument("--no-semantic-verifier", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector", default="IDEA-Research/grounding-dino-base")
    parser.add_argument(
        "--consensus-detector", default="IDEA-Research/grounding-dino-tiny"
    )
    parser.add_argument(
        "--single-model",
        action="store_true",
        help="Skip cross-model consensus for a fast CPU regression pass.",
    )
    args = parser.parse_args()

    helper = load_helper()
    verifier = None if args.no_semantic_verifier else helper.ClipCropVerifier(
        args.semantic_verifier, args.device
    )
    task_payload = json.loads(args.task_graph.read_text())
    task_graph = task_payload.get("task_graph", task_payload)
    vocabulary = helper.task_conditioned_vocabulary(
        task_payload["instruction"], task_graph, []
    )
    primary_processor = AutoProcessor.from_pretrained(
        args.detector, local_files_only=True
    )
    primary = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.detector, local_files_only=True
    ).to(args.device).eval()
    secondary_processor = secondary = None
    if not args.single_model:
        secondary_processor = AutoProcessor.from_pretrained(
            args.consensus_detector, local_files_only=True
        )
        secondary = AutoModelForZeroShotObjectDetection.from_pretrained(
            args.consensus_detector, local_files_only=True
        ).to(args.device).eval()

    records, tiles = [], []
    for episode in args.episode:
        metadata_path = args.extras_root / f"episode_{episode:06d}" / "ep_meta.json"
        metadata = json.loads(metadata_path.read_text())
        episode_labels, raw_episode_labels = set(), set()
        accepted_count = rejected_count = 0
        row = []
        for camera in (args.camera or CAMERAS):
            video_path = (
                args.video_root / f"observation.images.{camera}"
                / f"episode_{episode:06d}.mp4"
            )
            bgr, frame_index, frame_count = read_frame(
                video_path, args.frame_fraction
            )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            first = helper.ground_frame_hierarchical(
                rgb, vocabulary, primary_processor, primary,
                args.score_threshold, args.text_threshold, args.query_mode,
                verifier,
            )
            if args.single_model:
                fused, rejected = first, []
            else:
                second = helper.ground_frame_hierarchical(
                    rgb, vocabulary, secondary_processor, secondary,
                    args.score_threshold, args.text_threshold, args.query_mode,
                    verifier,
                )
                fused, rejected = helper.cross_model_consensus(first, second)
            raw_labels = sorted({item["label"] for item in fused})
            labels = sorted({
                item["label"] for item in fused
                if item.get("task_grounding_eligible", True)
            })
            episode_labels.update(labels)
            raw_episode_labels.update(raw_labels)
            accepted_count += len(fused)
            rejected_count += len(rejected)
            records.append({
                "episode": episode,
                "layout_id": metadata.get("layout_id"),
                "style_id": metadata.get("style_id"),
                "camera": camera,
                "frame": frame_index,
                "frame_count": frame_count,
                "labels": labels,
                "raw_labels": raw_labels,
                "detections": fused,
                "rejected_by_cross_model_consensus": rejected,
            })
            tile = draw_detections(bgr, fused)
            title = f"ep {episode:03d} L{metadata.get('layout_id')} {camera.split('_')[-1]}"
            cv2.putText(
                tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (255, 255, 255), 2, cv2.LINE_AA,
            )
            row.append(tile)
        tiles.append(cv2.hconcat(row))
        coverage = {
            label: label in episode_labels for label in TASK_CRITICAL
        }
        print(
            f"episode {episode:03d} layout={metadata.get('layout_id')}: "
            f"groundable={sorted(episode_labels)} raw={sorted(raw_episode_labels)} "
            f"coverage={coverage}"
        )

    per_episode = []
    for episode in args.episode:
        subset = [item for item in records if item["episode"] == episode]
        labels = sorted({label for item in subset for label in item["labels"]})
        per_episode.append({
            "episode": episode,
            "layout_id": subset[0]["layout_id"],
            "style_id": subset[0]["style_id"],
            "labels": labels,
            "critical_coverage": {
                label: label in labels for label in TASK_CRITICAL
            },
            "critical_recall_proxy": round(
                sum(label in labels for label in TASK_CRITICAL)
                / len(TASK_CRITICAL), 3
            ),
            "accepted_detections": sum(len(item["detections"]) for item in subset),
            "rejected_detections": sum(
                len(item["rejected_by_cross_model_consensus"]) for item in subset
            ),
        })
    payload = {
        "format": "graph_world_model.unseen_detection_eval.v1",
        "models": (
            [args.detector] if args.single_model
            else [args.detector, args.consensus_detector]
        ),
        "evaluation_mode": (
            "single_model_fast_regression"
            if args.single_model else "cross_model_consensus"
        ),
        "frame_fraction": args.frame_fraction,
        "vocabulary": vocabulary,
        "query_mode": args.query_mode,
        "semantic_verifier": (
            None if args.no_semantic_verifier else args.semantic_verifier
        ),
        "detection_queries": helper.detection_queries(
            vocabulary, descriptive=args.query_mode == "descriptive"
        )[0],
        "task_critical_concepts": list(TASK_CRITICAL),
        "episodes": per_episode,
        "camera_records": records,
        "aggregate": {
            "episode_count": len(per_episode),
            "mean_critical_recall_proxy": round(
                sum(item["critical_recall_proxy"] for item in per_episode)
                / len(per_episode), 3
            ),
            "concept_episode_support": dict(Counter(
                label for item in per_episode for label in item["labels"]
            )),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.contact_sheet.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    cv2.imwrite(str(args.contact_sheet), cv2.vconcat(tiles))
    print(f"wrote {args.output}")
    print(f"wrote {args.contact_sheet}")


if __name__ == "__main__":
    main()
