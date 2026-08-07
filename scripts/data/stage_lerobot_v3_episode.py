"""Stage a native LeRobot v3 episode for dependency-isolated perception.

Run `metadata` in an environment with pyarrow, then `video` in an environment
with OpenCV. The resulting directory is accepted by the regular cache script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CAMERAS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)


def metadata_stage(args):
    import numpy as np

    from graph_world_model.data.lerobot_v3 import (
        locate_video_segment,
        read_episode_control,
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    actions, proprio = read_episode_control(args.dataset_root, args.episode)
    actions_path = args.output_root / f"episode_{args.episode:06d}_actions.npz"
    proprio_path = args.output_root / f"episode_{args.episode:06d}_proprio.npz"
    np.savez_compressed(actions_path, action=actions)
    np.savez_compressed(proprio_path, proprio=proprio)
    segments = {
        camera: {
            **{
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in locate_video_segment(
                    args.dataset_root, camera, args.episode
                ).items()
            },
            "output_path": str(
                args.output_root / f"observation.images.{camera}"
                / f"episode_{args.episode:06d}.mp4"
            ),
        }
        for camera in args.camera or CAMERAS
    }
    manifest = {
        "format": "graph_world_model.lerobot_v3_staging.v1",
        "dataset_root": str(args.dataset_root),
        "episode": args.episode,
        "actions_npz": str(actions_path),
        "proprio_npz": str(proprio_path),
        "action_shape": list(actions.shape),
        "proprio_shape": list(proprio.shape),
        "cameras": segments,
        "video_complete": False,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2))
    print(args.manifest)


def video_stage(args):
    import cv2

    manifest = json.loads(args.manifest.read_text())
    frame_counts = {}
    for camera, segment in manifest["cameras"].items():
        source = Path(segment["video_path"])
        output = Path(segment["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f"could not open {source}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(segment["start_frame"]))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(segment["fps"]),
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"could not create {output}")
        written = 0
        for _ in range(int(segment["frame_count"])):
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(frame)
            written += 1
        capture.release()
        writer.release()
        if written != int(segment["frame_count"]):
            raise RuntimeError(
                f"{camera}: staged {written}/{segment['frame_count']} frames"
            )
        verify = cv2.VideoCapture(str(output))
        decoded = int(verify.get(cv2.CAP_PROP_FRAME_COUNT))
        verify.release()
        if decoded != written:
            raise RuntimeError(f"{camera}: encoded frame count {decoded} != {written}")
        frame_counts[camera] = written
        print(f"{camera}: {written} frames -> {output}", flush=True)
    manifest["video_complete"] = True
    manifest["staged_frame_counts"] = frame_counts
    args.manifest.write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="stage", required=True)
    metadata = subparsers.add_parser("metadata")
    metadata.add_argument("--dataset-root", type=Path, required=True)
    metadata.add_argument("--episode", type=int, required=True)
    metadata.add_argument("--output-root", type=Path, required=True)
    metadata.add_argument("--manifest", type=Path, required=True)
    metadata.add_argument("--camera", action="append")
    video = subparsers.add_parser("video")
    video.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    metadata_stage(args) if args.stage == "metadata" else video_stage(args)


if __name__ == "__main__":
    main()
