"""Cache a compact observation graph for every frame of one RoboCasa episode."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.episode_cache import (  # noqa: E402
    deduplicate_detections,
    slug,
    spatial_relations,
    track_box,
)


def read_video(path: Path) -> tuple[list, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    grays = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    capture.release()
    return grays, fps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--anchor-frame", type=int, default=300)
    args = parser.parse_args()

    raw = json.loads(args.detections.read_text())
    detections = deduplicate_detections(raw["detections"])
    by_camera: dict[str, list[dict]] = defaultdict(list)
    for detection in detections:
        by_camera[detection["camera"]].append(detection)

    nodes, tracks = [], {}
    frame_count, fps = None, None
    label_counts: Counter[tuple[str, str]] = Counter()
    camera_sizes = {}
    for camera, camera_detections in sorted(by_camera.items()):
        video = args.video_root / f"observation.images.{camera}" / f"episode_{args.episode:06d}.mp4"
        grays, camera_fps = read_video(video)
        if not grays:
            raise RuntimeError(f"video has no frames: {video}")
        if frame_count is not None and frame_count != len(grays):
            raise ValueError("camera videos have different frame counts")
        frame_count, fps = len(grays), camera_fps
        camera_sizes[camera] = [int(grays[0].shape[1]), int(grays[0].shape[0])]
        if not 0 <= args.anchor_frame < frame_count:
            raise ValueError(f"anchor frame {args.anchor_frame} outside 0..{frame_count - 1}")
        for detection in camera_detections:
            key = (camera, detection["label"])
            label_counts[key] += 1
            track_id = f"obs/{camera}/{slug(detection['label'])}/{label_counts[key]:02d}"
            nodes.append({
                "id": track_id,
                "type": "observed_object",
                "camera": camera,
                "label": detection["label"],
                "anchor_frame": args.anchor_frame,
                "anchor_bbox": detection["bbox"],
            })
            tracks[track_id] = track_box(grays, args.anchor_frame, detection["bbox"])
        print(f"{camera}: {len(grays)} frames, {len(camera_detections)} tracks")

    node_by_id = {node["id"]: node for node in nodes}
    frames = []
    previous_edges: set[tuple[str, str, str]] = set()
    for frame_index in range(frame_count or 0):
        states = [{"id": track_id, **track[frame_index]} for track_id, track in tracks.items()]
        edges = spatial_relations(states, node_by_id)
        edge_set = {tuple(edge) for edge in edges}
        frames.append({
            "frame": frame_index,
            "time_sec": round(frame_index / (fps or 1), 4),
            "node_states": states,
            "edges": edges,
            "edge_delta": {
                "added": [list(edge) for edge in sorted(edge_set - previous_edges)],
                "removed": [list(edge) for edge in sorted(previous_edges - edge_set)],
            },
        })
        previous_edges = edge_set

    cache = {
        "format": "graph_world_model.observation_episode.v1",
        "episode": args.episode,
        "frame_count": frame_count,
        "fps": fps,
        "cameras": sorted(by_camera),
        "camera_sizes": camera_sizes,
        "graph": {
            "persistent_nodes": nodes,
            "frames": frames,
        },
        "provenance": {
            "detector": "Qwen3-VL-8B-Instruct open-vocabulary grounding",
            "detector_anchor_frames": [args.anchor_frame],
            "temporal_propagation": "bidirectional pyramidal Lucas-Kanade optical flow",
            "coverage": "objects detected at the anchor frame only",
            "known_limitations": [
                "Objects visible only outside the anchor frame cannot be introduced.",
                "Tracking confidence is geometric, not semantic detection confidence.",
                "2-D relations are camera-local and must not be interpreted as metric 3-D truth.",
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cache, separators=(",", ":")))
    print(f"wrote {args.output} ({len(nodes)} persistent nodes, {len(frames)} frames)")


if __name__ == "__main__":
    main()
