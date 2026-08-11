"""Shared frozen visual encoder used by preprocessing and online policies."""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from robocasa_graph.settings import DINOV2_REPO


class MultiCameraDinoEncoder:
    def __init__(self, device: str = "cuda", repository: str | None = None) -> None:
        self.device = torch.device(device)
        repo = str(repository or DINOV2_REPO)
        self.model = torch.hub.load(repo, "dinov2_vits14", source="local").to(self.device).eval()
        self.model.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, images: dict[str, np.ndarray], cameras: list[str]) -> np.ndarray:
        batch = np.stack([images[camera] for camera in cameras])
        tensor = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        tensor = torch.nn.functional.interpolate(
            tensor, (224, 224), mode="bilinear", align_corners=False
        )
        tensor = (tensor - self.mean) / self.std
        amp = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with amp:
            features = self.model(tensor).float()
        return features.reshape(-1).cpu().numpy()
