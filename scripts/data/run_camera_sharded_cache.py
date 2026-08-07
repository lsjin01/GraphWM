"""Run or resume per-camera caches and merge them into one episode artifact."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from graph_world_model.perception.cache_merge import merge_camera_caches


CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)


def parse_shards(values: list[str]) -> dict[str, Path]:
    output = {}
    for value in values:
        camera, separator, raw_path = value.partition("=")
        if not separator or camera not in CAMERAS or not raw_path:
            raise ValueError(f"invalid --shard {value!r}; expected CAMERA=PATH")
        if camera in output:
            raise ValueError(f"duplicate shard override for {camera}")
        output[camera] = Path(raw_path)
    return output


def validate_shard(
    payload: dict,
    *,
    camera: str,
    episode: int,
    instruction: str,
    frame_start: int,
    frame_end: int | None,
    detector: str,
    consensus_detector: str,
    tracker: str,
    semantic_verifier: str,
) -> None:
    expected = {
        "episode": episode,
        "instruction": instruction,
        "cameras": [camera],
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(
                f"{camera} shard mismatch for {key}: "
                f"{payload.get(key)!r} != {value!r}"
            )
    provenance = payload.get("provenance", {})
    source_range = provenance.get("source_frame_range")
    if not source_range or source_range[0] != frame_start:
        raise ValueError(f"{camera} shard has wrong source range: {source_range}")
    if frame_end is not None and source_range[1] != frame_end:
        raise ValueError(f"{camera} shard has wrong source range: {source_range}")
    for key, value in {
        "detector": detector,
        "consensus_detector": consensus_detector,
        "tracker": tracker,
        "semantic_verifier": semantic_verifier,
    }.items():
        if provenance.get(key) != value:
            raise ValueError(
                f"{camera} shard mismatch for {key}: "
                f"{provenance.get(key)!r} != {value!r}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--camera", action="append", choices=CAMERAS)
    parser.add_argument(
        "--shard",
        action="append",
        default=[],
        help="Adopt an existing cache with CAMERA=PATH; repeat as needed.",
    )
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-end", type=int)
    parser.add_argument("--anchor-frame", type=int, default=300)
    parser.add_argument("--validation-stride", type=int, default=150)
    parser.add_argument("--adaptive-keyframes", type=int, default=4)
    parser.add_argument("--min-keyframe-support", type=int, default=2)
    parser.add_argument("--max-objects-per-camera", type=int, default=12)
    parser.add_argument("--device", default="cuda")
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
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cameras = args.camera or list(CAMERAS)
    overrides = parse_shards(args.shard)
    unknown = set(overrides) - set(cameras)
    if unknown:
        raise ValueError(f"shard overrides supplied for unselected cameras: {unknown}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_script = Path(__file__).with_name("cache_grounded_sam2_episode.py")
    entries = []
    payloads = []

    for camera in cameras:
        path = overrides.get(
            camera, args.output_dir / f"episode_{args.episode:06d}_{camera}.json"
        )
        command = [
            sys.executable,
            str(cache_script),
            "--video-root", str(args.video_root),
            "--episode", str(args.episode),
            "--instruction", args.instruction,
            "--output", str(path),
            "--camera", camera,
            "--frame-start", str(args.frame_start),
            "--anchor-frame", str(args.anchor_frame),
            "--validation-stride", str(args.validation_stride),
            "--adaptive-keyframes", str(args.adaptive_keyframes),
            "--min-keyframe-support", str(args.min_keyframe_support),
            "--max-objects-per-camera", str(args.max_objects_per_camera),
            "--device", args.device,
            "--detector", args.detector,
            "--consensus-detector", args.consensus_detector,
            "--semantic-verifier", args.semantic_verifier,
            "--tracker", args.tracker,
        ]
        if args.frame_end is not None:
            command.extend(["--frame-end", str(args.frame_end)])

        status = "planned"
        if path.exists() and not args.force:
            payload = json.loads(path.read_text())
            validate_shard(
                payload,
                camera=camera,
                episode=args.episode,
                instruction=args.instruction,
                frame_start=args.frame_start,
                frame_end=args.frame_end,
                detector=args.detector,
                consensus_detector=args.consensus_detector,
                tracker=args.tracker,
                semantic_verifier=args.semantic_verifier,
            )
            payloads.append(payload)
            status = "reused"
        elif not args.dry_run:
            subprocess.run(command, check=True)
            payload = json.loads(path.read_text())
            validate_shard(
                payload,
                camera=camera,
                episode=args.episode,
                instruction=args.instruction,
                frame_start=args.frame_start,
                frame_end=args.frame_end,
                detector=args.detector,
                consensus_detector=args.consensus_detector,
                tracker=args.tracker,
                semantic_verifier=args.semantic_verifier,
            )
            payloads.append(payload)
            status = "generated"
        entries.append({
            "camera": camera,
            "path": str(path),
            "status": status,
            "command": command,
        })

    merged_path = args.output_dir / f"episode_{args.episode:06d}_all_cameras.json"
    status = "dry_run"
    if len(payloads) == len(cameras):
        merged = merge_camera_caches(payloads)
        merged["provenance"]["camera_shard_files"] = [
            entry["path"] for entry in entries
        ]
        merged_path.write_text(json.dumps(merged, separators=(",", ":")))
        status = "complete"
    manifest = {
        "format": "graph_world_model.camera_sharded_run.v1",
        "status": status,
        "episode": args.episode,
        "instruction": args.instruction,
        "entries": entries,
        "merged_cache": str(merged_path),
    }
    manifest_path = args.output_dir / "camera_sharded_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"{manifest_path}: {status}")


if __name__ == "__main__":
    main()
