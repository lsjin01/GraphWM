"""Generate and verify a hierarchical task graph with a locally cached Qwen3-VL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from graph_world_model.task.llm_hierarchy import HierarchicalTaskGraphExtractor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--joint-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.joint_json.read_text())

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto", local_files_only=True
    )

    def generate(prompt: str) -> str:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
        tokens = tokens[:, inputs["input_ids"].shape[1]:]
        return processor.batch_decode(tokens, skip_special_tokens=True)[0]

    extractor = HierarchicalTaskGraphExtractor(generate, backend_name=args.model)
    graph = extractor.extract(source["instruction"], source["scene_graph"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, indent=2))
    print(args.output)


if __name__ == "__main__":
    main()
