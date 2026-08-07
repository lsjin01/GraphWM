"""Check that a full unseen-scene cache run is ready before loading models."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import scan_cache_dir


CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)


def resolve_manifest_path(manifest_path: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate
    return manifest_path.parent / candidate


def cached_model_report(model_ids: list[str]) -> list[dict]:
    cache = scan_cache_dir()
    repositories = {repo.repo_id: repo for repo in cache.repos}
    output = []
    for model_id in model_ids:
        repo = repositories.get(model_id)
        revisions = list(repo.revisions) if repo is not None else []
        files = [
            file
            for revision in revisions
            for file in revision.files
        ]
        output.append({
            "model_id": model_id,
            "cached": repo is not None,
            "revision_count": len(revisions),
            "size_bytes": sum(file.size_on_disk for file in files),
            "has_safetensors": any(
                file.file_name.endswith(".safetensors") for file in files
            ),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--detector", default="IDEA-Research/grounding-dino-base"
    )
    parser.add_argument(
        "--consensus-detector", default="IDEA-Research/grounding-dino-tiny"
    )
    parser.add_argument(
        "--semantic-verifier", default="openai/clip-vit-base-patch32"
    )
    parser.add_argument("--tracker", default="facebook/sam2.1-hiera-tiny")
    args = parser.parse_args()

    manifest_path = args.video_root / "staging_manifest.json"
    checks = {}
    if not manifest_path.exists():
        checks["staging_manifest"] = {
            "passed": False,
            "reason": f"missing {manifest_path}",
        }
        manifest = {}
    else:
        manifest = json.loads(manifest_path.read_text())
        checks["staging_manifest"] = {
            "passed": (
                manifest.get("episode") == args.episode
                and manifest.get("video_complete") is True
            ),
            "episode": manifest.get("episode"),
            "video_complete": manifest.get("video_complete"),
        }

    camera_reports = []
    expected_frames = None
    for camera in CAMERAS:
        metadata = manifest.get("cameras", {}).get(camera, {})
        source = Path(metadata.get("video_path", ""))
        staged = resolve_manifest_path(
            manifest_path, metadata.get("output_path", "")
        )
        frame_count = metadata.get("frame_count")
        if expected_frames is None:
            expected_frames = frame_count
        camera_reports.append({
            "camera": camera,
            "source_exists": source.is_file(),
            "staged_exists": staged.is_file(),
            "frame_count": frame_count,
            "fps": metadata.get("fps"),
            "passed": (
                bool(metadata)
                and (source.is_file() or staged.is_file())
                and frame_count == expected_frames
            ),
        })
    checks["cameras"] = {
        "passed": bool(camera_reports) and all(
            item["passed"] for item in camera_reports
        ),
        "items": camera_reports,
    }

    control_reports = []
    for key, array_key, shape_key in (
        ("actions_npz", "action", "action_shape"),
        ("proprio_npz", "proprio", "proprio_shape"),
    ):
        path = resolve_manifest_path(manifest_path, manifest.get(key, ""))
        passed, actual_shape, reason = False, None, None
        try:
            with np.load(path) as payload:
                actual_shape = list(payload[array_key].shape)
            passed = (
                actual_shape == manifest.get(shape_key)
                and actual_shape[0] == expected_frames
            )
        except Exception as error:  # Report all staging failures in one pass.
            reason = str(error)
        control_reports.append({
            "kind": array_key,
            "path": str(path),
            "shape": actual_shape,
            "passed": passed,
            **({"reason": reason} if reason else {}),
        })
    checks["control"] = {
        "passed": all(item["passed"] for item in control_reports),
        "items": control_reports,
    }

    model_reports = cached_model_report([
        args.detector,
        args.consensus_detector,
        args.semantic_verifier,
        args.tracker,
    ])
    clip_report = next(
        item for item in model_reports
        if item["model_id"] == args.semantic_verifier
    )
    checks["models"] = {
        "passed": (
            all(item["cached"] for item in model_reports)
            and clip_report["has_safetensors"]
        ),
        "items": model_reports,
        "clip_safe_weights_required": True,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(args.output_dir)
    checks["disk"] = {
        "passed": disk.free >= 10 * 1024**3,
        "free_bytes": disk.free,
        "minimum_free_bytes": 10 * 1024**3,
    }
    cuda_available = torch.cuda.is_available()
    checks["cuda"] = {
        "passed": cuda_available,
        "available": cuda_available,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "reason": (
            None if cuda_available
            else "PyTorch CUDA is not visible in the current execution sandbox."
        ),
    }
    required = ("staging_manifest", "cameras", "control", "models", "disk", "cuda")
    report = {
        "format": "graph_world_model.unseen_pipeline_preflight.v1",
        "episode": args.episode,
        "ready": all(checks[key]["passed"] for key in required),
        "checks": checks,
        "blocking_checks": [
            key for key in required if not checks[key]["passed"]
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "ready": report["ready"],
        "blocking_checks": report["blocking_checks"],
    }, indent=2))


if __name__ == "__main__":
    main()
