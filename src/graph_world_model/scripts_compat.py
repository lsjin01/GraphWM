"""Small wrappers around locally cached frozen foundation encoders."""

from __future__ import annotations

import numpy as np
import torch


@torch.inference_mode()
def encode_texts(labels: list[str], instructions: list[str], device: torch.device):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast
    name = "openai/clip-vit-base-patch32"
    tokenizer = CLIPTokenizerFast.from_pretrained(name, local_files_only=True)
    model = CLIPTextModelWithProjection.from_pretrained(name, local_files_only=True).eval().to(device)
    def run(texts):
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        return model(**inputs).text_embeds.float().cpu().numpy().astype(np.float32)
    return run(labels), run(instructions)[None, 0]
