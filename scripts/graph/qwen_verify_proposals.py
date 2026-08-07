"""Verify grounded proposals in context with a locally cached vision-language model."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def parse_json_array(text: str) -> list[dict]:
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        raise ValueError(f"no JSON array in verifier output: {text}")
    return json.loads(match.group(0))


def annotated_image(image, detections):
    canvas = image.copy()
    for index, detection in enumerate(detections):
        x1, y1, x2, y2 = map(int, detection["bbox_px"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            canvas, f"{index}:{detection['label']}", (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 0, 0), 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"{index}:{detection['label']}", (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 255), 1, cv2.LINE_AA,
        )
    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    args = parser.parse_args()

    payload = json.loads(args.cache.read_text())
    frame_index = payload["provenance"]["anchor_frames"][0]
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    verified, raw = {}, {}
    for camera, detections in payload["provenance"]["anchor_detections"].items():
        video = cv2.VideoCapture(str(
            args.video_root / f"observation.images.{camera}"
            / f"episode_{payload['episode']:06d}.mp4"
        ))
        video.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, image = video.read()
        video.release()
        if not ok:
            raise RuntimeError(camera)
        labels = [{"id": index, "claimed_label": item["label"]} for index, item in enumerate(detections)]
        prompt = f"""You are verifying object detector proposals in a robot kitchen.
The image has numbered yellow boxes. Candidate claims:
{json.dumps(labels)}

Instruction context: {payload['instruction']}
For every candidate, decide whether the pixels inside and immediately around its
box visually support the claimed label. Reject a label inferred only from the
task, reject a robot region mislabeled as a fixture, and reject a shelf or
cabinet mislabeled as an appliance. A box may cover part of an object.
Return ONLY one JSON array with exactly one item per id:
{{"id":0,"valid":true,"corrected_label":"same or better visible noun","reason":"short visual evidence"}}
Do not add candidates."""
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": annotated_image(image, detections)},
                {"type": "text", "text": prompt},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=900, do_sample=False)
        text = processor.batch_decode(
            generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )[0]
        raw[camera] = text
        verified[camera] = parse_json_array(text)
        print(camera, [(item["id"], item["valid"], item["corrected_label"]) for item in verified[camera]])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"verified": verified, "raw": raw}, indent=2))


if __name__ == "__main__":
    main()
