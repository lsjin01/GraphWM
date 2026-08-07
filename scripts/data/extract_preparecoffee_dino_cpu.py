#!/usr/bin/env python3
"""Fill missing PrepareCoffee DINOv2 features using CPU workers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import av
import numpy as np
import torch


CAMS = [
    "observation.images.robot0_agentview_left",
    "observation.images.robot0_eye_in_hand",
    "observation.images.robot0_agentview_right",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=514)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("ROBOCASA_DATA_ROOT", "/dataset/robocasa365")),
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    dataset = (
        args.data_root
        / "raw_datasets/v1.0/target/composite/PrepareCoffee/20250812/lerobot"
    )
    output = args.data_root / "features_v2/PrepareCoffee"
    output.mkdir(parents=True, exist_ok=True)
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(images: np.ndarray) -> np.ndarray:
        outputs = []
        for start in range(0, len(images), 64):
            x = torch.from_numpy(images[start : start + 64])
            x = x.permute(0, 3, 1, 2).float().div_(255)
            x = torch.nn.functional.interpolate(
                x, size=224, mode="bilinear", align_corners=False
            )
            outputs.append(model((x - mean) / std))
        return torch.cat(outputs).numpy().astype(np.float32)

    for episode in range(args.worker, args.episodes, args.workers):
        target = output / f"episode_{episode:06d}.npz"
        if target.exists():
            continue
        per_camera, common_indices = [], None
        try:
            for camera in CAMS:
                path = (
                    dataset
                    / "videos/chunk-000"
                    / camera
                    / f"episode_{episode:06d}.mp4"
                )
                container = av.open(str(path))
                frames = np.stack(
                    [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
                )
                container.close()
                indices = np.arange(0, len(frames), args.stride, dtype=np.int64)
                if common_indices is None:
                    common_indices = indices
                else:
                    common_indices = common_indices[: min(len(common_indices), len(indices))]
                per_camera.append(encode(frames[indices]))
            length = min(len(item) for item in per_camera)
            np.savez_compressed(
                target,
                feat=np.stack([item[:length] for item in per_camera], axis=1),
                idx=common_indices[:length],
            )
            print(f"worker={args.worker} episode={episode} done", flush=True)
        except Exception as error:
            print(f"worker={args.worker} episode={episode} ERROR {error!r}", flush=True)


if __name__ == "__main__":
    main()
