"""Re-query open-vocabulary detection whenever the active task leaf changes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "data"))

from cache_grounded_sam2_episode import (  # noqa: E402
    ground_frame_hierarchical,
    read_camera_episode,
)
from graph_world_model.perception.task_transition_grounding import (  # noqa: E402
    associate_transition_detections,
    task_transition_queries,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--task-state", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=3014)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", action="append", dest="cameras")
    parser.add_argument("--detector", default="IDEA-Research/grounding-dino-base")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=.28)
    parser.add_argument("--text-threshold", type=float, default=.22)
    parser.add_argument(
        "--schedule-only", action="store_true",
        help="Write transition frames and queries without loading the detector.",
    )
    args = parser.parse_args()

    graph = json.loads(args.graph.read_text())
    task_state = json.loads(args.task_state.read_text())
    events = task_transition_queries(task_state["task_graph"], task_state["frames"])
    cameras = args.cameras or [
        "robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"
    ]
    if args.schedule_only:
        output = {
            "format": "graph_world_model.task_transition_query_schedule.v1",
            "episode": args.episode,
            "events": events,
        }
    else:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        processor = AutoProcessor.from_pretrained(args.detector, local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            args.detector, local_files_only=True
        ).to(args.device).eval()
        videos = {
            camera: read_camera_episode(args.video_root, camera, args.episode)[0]
            for camera in cameras
        }
        runtime_events = []
        for event in events:
            detections_by_camera = {}
            for camera, frames in videos.items():
                detections_by_camera[camera] = ground_frame_hierarchical(
                    frames[event["frame"]], event["vocabulary"], processor, model,
                    args.score_threshold, args.text_threshold,
                    query_mode="descriptive",
                )
            runtime_events.append(associate_transition_detections(
                event, detections_by_camera, graph["scene_graph"]
            ))
        output = {
            "format": "graph_world_model.task_transition_runtime_grounding.v1",
            "episode": args.episode,
            "detector": args.detector,
            "cameras": cameras,
            "events": runtime_events,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2))
    print(f"wrote {args.output}: {len(events)} task-transition query events")


if __name__ == "__main__":
    main()
