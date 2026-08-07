"""Probe task-conditioned parent-crop part recall without running SAM2 tracking."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def load_cache_module():
    path = Path(__file__).with_name("cache_grounded_sam2_episode.py")
    spec = importlib.util.spec_from_file_location("cache_grounded_sam2_episode", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--camera", action="append")
    parser.add_argument("--frame", type=int, action="append")
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--semantic-verifier")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    helper = load_cache_module()
    vocabulary = helper.task_conditioned_vocabulary(args.instruction)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.model, local_files_only=True
    ).to(args.device).eval()
    semantic_verifier = (
        helper.ClipCropVerifier(args.semantic_verifier, args.device)
        if args.semantic_verifier else None
    )
    cameras = args.camera or [
        "robot0_agentview_left",
        "robot0_agentview_right",
        "robot0_eye_in_hand",
    ]
    requested_frames = args.frame or [0, 150, 300, 450, 600]
    results = []
    for camera in cameras:
        frames, _ = helper.read_camera_episode(
            args.dataset_root, camera, args.episode
        )
        for frame in requested_frames:
            if frame >= len(frames):
                continue
            detections = helper.ground_frame_hierarchical(
                frames[frame],
                vocabulary,
                processor,
                model,
                .32,
                .25,
                semantic_verifier=semantic_verifier,
            )
            results.append({
                "camera": camera,
                "frame": frame,
                "detections": detections,
            })
            print(
                camera, frame,
                [(item["label"], item["score"], item.get("source_stage"))
                 for item in detections],
                flush=True,
            )
    payload = {
        "format": "graph_world_model.hierarchical_part_probe.v1",
        "dataset_root": str(args.dataset_root),
        "episode": args.episode,
        "instruction": args.instruction,
        "model": args.model,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
