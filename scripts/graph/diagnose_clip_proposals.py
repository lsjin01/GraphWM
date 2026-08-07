"""Rank Grounding DINO proposal crops with a locally cached CLIP model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoProcessor, CLIPConfig, CLIPModel


def contextual_crop(image, box, context=0.25):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * context, (y2 - y1) * context
    x1, y1 = max(0, int(x1 - dx)), max(0, int(y1 - dy))
    x2, y2 = min(width, int(x2 + dx)), min(height, int(y2 + dy))
    return Image.fromarray(image[y1:y2, x1:x2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--safetensors", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.cache.read_text())
    frame = payload["provenance"]["anchor_frames"][0]
    vocabulary = [
        label for label in payload["vocabulary"]
        if label not in {"robot"} and "coffee-grinder" not in label
    ]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    if args.safetensors:
        model = CLIPModel(CLIPConfig.from_pretrained(args.model, local_files_only=True))
        missing, unexpected = model.load_state_dict(
            load_file(args.safetensors), strict=False
        )
        unexpected = [
            key for key in unexpected if not key.endswith("embeddings.position_ids")
        ]
        if missing or unexpected:
            raise RuntimeError(
                f"incompatible CLIP checkpoint: missing={missing}, unexpected={unexpected}"
            )
    else:
        model = CLIPModel.from_pretrained(args.model, local_files_only=True)
    model = model.to(args.device).eval()
    texts = [f"a close-up photo of a {label} in a robot kitchen" for label in vocabulary]

    for camera, detections in payload["provenance"]["anchor_detections"].items():
        video = cv2.VideoCapture(str(
            args.video_root / f"observation.images.{camera}"
            / f"episode_{payload['episode']:06d}.mp4"
        ))
        video.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = video.read()
        video.release()
        if not ok:
            raise RuntimeError(camera)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        crops = [contextual_crop(image, detection["bbox_px"]) for detection in detections]
        inputs = processor(
            images=crops, text=texts, padding=True, return_tensors="pt"
        ).to(args.device)
        with torch.inference_mode():
            probabilities = model(**inputs).logits_per_image.softmax(dim=-1).cpu()
        print(f"\n{camera}")
        for detection, scores in zip(detections, probabilities):
            ranking = scores.argsort(descending=True)
            top = [
                (vocabulary[index], round(float(scores[index]), 3))
                for index in ranking[:4]
            ]
            label_index = vocabulary.index(detection["label"]) if detection["label"] in vocabulary else None
            rank = (
                int((ranking == label_index).nonzero()[0]) + 1
                if label_index is not None else None
            )
            print(detection["label"], detection["score"], "rank", rank, top)


if __name__ == "__main__":
    main()
