"""Compare open-vocabulary detector checkpoints on identical episode frames."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import torch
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
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=.32)
    parser.add_argument("--text-threshold", type=float, default=.25)
    args = parser.parse_args()
    helper = load_cache_module()
    payload = json.loads(args.cache.read_text())
    frame_index = payload["provenance"]["anchor_frames"][0]

    images = {}
    for camera in payload["cameras"]:
        video = cv2.VideoCapture(str(
            args.video_root / f"observation.images.{camera}"
            / f"episode_{payload['episode']:06d}.mp4"
        ))
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, image = video.read()
        video.release()
        if not ok:
            raise RuntimeError(camera)
        images[camera] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    all_results = {}
    for model_id in args.model:
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, local_files_only=True
        ).to(args.device).eval()
        print(f"\n{model_id}")
        for camera, image in images.items():
            detections = helper.ground_frame(
                image, payload["vocabulary"], processor, model,
                args.score_threshold, args.text_threshold,
            )
            all_results.setdefault(camera, {})[model_id] = detections
            print(camera, [(item["label"], item["score"]) for item in detections])
        del model
        torch.cuda.empty_cache()
    if len(args.model) == 2:
        print("\nENSEMBLE CONSENSUS")
        for camera, results in all_results.items():
            fused, rejected = helper.cross_model_consensus(
                results[args.model[0]], results[args.model[1]]
            )
            print(camera, [(item["label"], item["score"]) for item in fused])


if __name__ == "__main__":
    main()
