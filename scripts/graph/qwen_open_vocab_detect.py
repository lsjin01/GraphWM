"""Run a cached Qwen3-VL checkpoint as an open-vocabulary grounding backend.

This is an offline research adapter. Production should replace it with a
calibrated detector/segmenter while preserving the Detection JSON contract.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


PROMPT = """Inspect this robot kitchen image. Detect every clearly visible:
- robot arm or gripper
- manipulable object, container, food item
- appliance, cabinet, counter, sink, rack
- interactive part such as door, handle, button, knob, or dispenser

Use open vocabulary: name what is visually evident and do not assume simulator
fixture identities. Return ONLY a JSON array. Each item must be:
{"label":"short lowercase noun phrase","bbox_2d":[x1,y1,x2,y2]}
Coordinates use the 0..1000 image scale. Include partially visible items, but
do not invent hidden objects."""


def parse_array(text: str) -> list[dict]:
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        raise ValueError(f"model did not return a JSON array: {text}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        # Generative grounders occasionally omit punctuation in one item.
        # Recover only independently verifiable label/box pairs; never invent one.
        recovered = []
        pattern = re.compile(
            r'\{\s*"label"\s*:\s*"([^"]+)"\s*,?\s*'
            r'"bbox_2d"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*'
            r'([0-9.]+)\s*,\s*([0-9.]+)\s*\]\s*\}'
        )
        for item in pattern.finditer(match.group(0)):
            recovered.append({
                "label": item.group(1),
                "bbox_2d": [float(item.group(index)) for index in range(2, 6)],
            })
        if not recovered:
            raise
        return recovered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--image", type=Path, action="append", required=True)
    parser.add_argument("--camera", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.image) != len(args.camera):
        parser.error("--image and --camera counts must match")

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    results = []
    raw_outputs = {}
    for camera, image_path in zip(args.camera, args.image):
        image = Image.open(image_path).convert("RGB")
        messages = [{
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}],
        }]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=900, do_sample=False)
        generated = generated[:, inputs["input_ids"].shape[1]:]
        text = processor.batch_decode(generated, skip_special_tokens=True)[0]
        raw_outputs[camera] = text
        for item in parse_array(text):
            box = [max(0.0, min(1.0, float(value) / 1000.0)) for value in item["bbox_2d"]]
            results.append({
                "camera": camera,
                "label": item["label"],
                "bbox": box,
                "score": None,
                "source": "qwen3_vl_grounding",
            })
        # Checkpoint each view because loading/inference is expensive.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(
            {"detections": results, "raw_model_outputs": raw_outputs}, indent=2
        ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"detections": results, "raw_model_outputs": raw_outputs}, indent=2
    ))
    print(args.output)


if __name__ == "__main__":
    main()
