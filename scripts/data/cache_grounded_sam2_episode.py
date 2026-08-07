"""Build an unseen-scene graph cache with Grounding DINO and SAM2 masks."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2VideoModel,
    Sam2VideoProcessor,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from graph_world_model.perception.episode_cache import slug, spatial_relations  # noqa: E402
from graph_world_model.perception.track_dynamics import add_track_dynamics  # noqa: E402
from graph_world_model.perception.clip_verifier import ClipCropVerifier  # noqa: E402
from graph_world_model.perception.control_evidence import load_control_evidence  # noqa: E402
from graph_world_model.data.lerobot_v3 import (  # noqa: E402
    read_episode_control,
    read_staged_video_episode,
    read_video_episode,
)
from graph_world_model.perception.grounded_sam2 import (  # noqa: E402
    canonical_detection_label,
    class_aware_box_fusion,
    class_aware_nms,
    cross_model_consensus,
    detection_queries,
    detection_sanity_filter,
    discover_keyframe_tracklets,
    enforce_part_parent_hierarchy,
    mask_state,
    select_adaptive_keyframes,
    select_graph_detections,
    task_conditioned_vocabulary,
)


def read_rgb_video(path: Path) -> tuple[list, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames, fps


def read_camera_episode(video_root: Path, camera: str, episode: int):
    """Support extracted episode MP4s and native LeRobot v3 datasets."""
    if (video_root / "meta" / "info.json").exists():
        return read_video_episode(video_root, camera, episode)
    if (video_root / "staging_manifest.json").exists():
        return read_staged_video_episode(video_root, camera)
    path = (
        video_root / f"observation.images.{camera}"
        / f"episode_{episode:06d}.mp4"
    )
    return read_rgb_video(path)


def ground_frame(
    image,
    vocabulary,
    processor,
    model,
    score_threshold,
    text_threshold,
    apply_hierarchy=True,
    query_mode="descriptive",
):
    pil_image = Image.fromarray(image)
    queries, query_to_label = detection_queries(
        vocabulary, descriptive=query_mode == "descriptive"
    )
    inputs = processor(images=pil_image, text=[queries], return_tensors="pt").to(
        model.device
    )
    with torch.inference_mode():
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs,
        threshold=score_threshold,
        text_threshold=text_threshold,
        target_sizes=[(pil_image.height, pil_image.width)],
    )[0]
    detections = []
    for raw_label, score, box in zip(
        result["text_labels"], result["scores"], result["boxes"]
    ):
        label, matched_query = canonical_detection_label(
            raw_label, queries, query_to_label
        )
        box = [max(0.0, float(value)) for value in box.tolist()]
        box[2] = min(float(pil_image.width), box[2])
        box[3] = min(float(pil_image.height), box[3])
        if box[2] - box[0] < 3 or box[3] - box[1] < 3:
            continue
        detections.append({
            "label": label,
            "raw_label": raw_label,
            "matched_query": matched_query,
            "score": round(float(score), 4),
            "bbox_px": [round(value, 2) for value in box],
        })
    consolidated = (
        class_aware_box_fusion(detections)
        if query_mode == "descriptive" else class_aware_nms(detections)
    )
    filtered = detection_sanity_filter(
        consolidated, pil_image.width, pil_image.height
    )
    return enforce_part_parent_hierarchy(filtered) if apply_hierarchy else filtered


def ground_frame_hierarchical(
    image,
    vocabulary,
    processor,
    model,
    score_threshold,
    text_threshold,
    query_mode="descriptive",
    semantic_verifier=None,
):
    """Detect entities globally, then task-critical parts inside parent crops."""
    part_labels = {"button", "dispenser", "knob", "handle"}
    entity_vocabulary = [
        label for label in vocabulary if label not in part_labels
    ]
    detections = ground_frame(
        image, entity_vocabulary, processor, model,
        score_threshold, text_threshold, apply_hierarchy=False,
        query_mode=query_mode,
    )
    if semantic_verifier is not None:
        detections = semantic_verifier.verify(image, detections)
    parents = [
        item for item in detections
        if item["label"] == "coffee machine"
        and item.get("task_grounding_eligible", True)
    ]
    requested_parts = [label for label in vocabulary if label in part_labels]
    height, width = image.shape[:2]
    for parent_index, parent in enumerate(parents):
        if not requested_parts:
            break
        x1, y1, x2, y2 = parent["bbox_px"]
        pad_x, pad_y = (x2 - x1) * .06, (y2 - y1) * .06
        ix1, iy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        ix2, iy2 = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
        crop = image[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            continue
        parts = ground_frame(
            crop, requested_parts, processor, model,
            min(score_threshold, .20), min(text_threshold, .18),
            apply_hierarchy=False,
            query_mode=query_mode,
        )
        translated_parts = []
        for part in parts:
            if part["label"] not in requested_parts:
                continue
            px1, py1, px2, py2 = part["bbox_px"]
            parent_width = max(1.0, x2 - x1)
            parent_height = max(1.0, y2 - y1)
            translated_bbox = [
                round(px1 + ix1, 2), round(py1 + iy1, 2),
                round(px2 + ix1, 2), round(py2 + iy1, 2),
            ]
            translated_parts.append({
                **part,
                "bbox_px": translated_bbox,
                "parent_bbox_px": parent["bbox_px"],
                "bbox_parent_norm": [
                    round((translated_bbox[0] - x1) / parent_width, 4),
                    round((translated_bbox[1] - y1) / parent_height, 4),
                    round((translated_bbox[2] - x1) / parent_width, 4),
                    round((translated_bbox[3] - y1) / parent_height, 4),
                ],
                "semantic_status": "verified_part",
                "task_grounding_eligible": True,
                "parent_detection_index": parent_index,
                "source_stage": "parent_conditioned_crop",
            })
        if semantic_verifier is not None and translated_parts:
            translated_parts = semantic_verifier.verify(image, translated_parts)
            for part in translated_parts:
                eligible = part.get("task_grounding_eligible", False)
                part["semantic_status"] = (
                    "verified_part_clip"
                    if eligible else part.get("semantic_status", "clip_uncertain")
                )
        detections.extend(translated_parts)
    if not parents:
        # Keep global part proposals only as unassigned evidence. They are never
        # promoted to a parent or allowed to ground a task entity.
        parts = ground_frame(
            image, requested_parts, processor, model,
            score_threshold, text_threshold, apply_hierarchy=False,
            query_mode=query_mode,
        ) if requested_parts else []
        detections.extend(
            part for part in parts if part["label"] in requested_parts
        )
    return enforce_part_parent_hierarchy(class_aware_nms(detections))


def track_with_sam2(frames, detections, processor, model, anchor_frame):
    height, width = frames[0].shape[:2]
    session = processor.init_video_session(
        video=frames,
        inference_device=model.device,
        inference_state_device="cpu",
        # Keeping all 745 preprocessed 1024² frames on CUDA costs >9 GiB
        # per view. SAM2 moves only the requested frame features to CUDA.
        processing_device="cpu",
        video_storage_device="cpu",
        max_vision_features_cache_size=2,
        dtype=next(model.parameters()).dtype,
    )
    object_ids = list(range(1, len(detections) + 1))
    processor.add_inputs_to_inference_session(
        inference_session=session,
        frame_idx=anchor_frame,
        obj_ids=object_ids,
        input_boxes=[[detection["bbox_px"] for detection in detections]],
    )
    states = {frame: {} for frame in range(len(frames))}

    def consume(reverse):
        maximum = anchor_frame + 1 if reverse else len(frames) - anchor_frame
        iterator = model.propagate_in_video_iterator(
            session,
            start_frame_idx=anchor_frame,
            max_frame_num_to_track=maximum,
            reverse=reverse,
            show_progress_bar=False,
        )
        for output in iterator:
            masks = processor.post_process_masks(
                [output.pred_masks],
                original_sizes=[[height, width]],
                binarize=False,
            )[0]
            for object_id, mask in zip(session.obj_ids, masks):
                states[int(output.frame_idx)][int(object_id)] = mask_state(mask, width, height)

    with torch.inference_mode():
        consume(False)
        consume(True)
    return states


def track_with_sam2_multi_anchor(frames, detections, processor, model):
    """Track proposal groups from the frame where each instance is clearest."""
    grouped = defaultdict(list)
    for global_id, detection in enumerate(detections, start=1):
        grouped[int(detection["anchor_frame"])].append((global_id, detection))
    states = {frame: {} for frame in range(len(frames))}
    for anchor_frame, group in sorted(grouped.items()):
        local_states = track_with_sam2(
            frames, [item[1] for item in group], processor, model, anchor_frame
        )
        for frame, frame_states in local_states.items():
            for local_id, (global_id, _) in enumerate(group, start=1):
                if local_id in frame_states:
                    states[frame][global_id] = frame_states[local_id]
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-root", type=Path, required=True)
    task_source = parser.add_mutually_exclusive_group(required=True)
    task_source.add_argument("--task-graph", type=Path)
    task_source.add_argument(
        "--instruction",
        help="Bootstrap perception directly from language before a task graph exists.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument(
        "--camera",
        action="append",
        choices=(
            "robot0_agentview_left",
            "robot0_agentview_right",
            "robot0_eye_in_hand",
        ),
        help="Restrict processing to selected cameras; repeat for multiple views.",
    )
    parser.add_argument(
        "--frame-start", type=int, default=0,
        help="First source frame to process (inclusive).",
    )
    parser.add_argument(
        "--frame-end", type=int,
        help="Last source frame to process (exclusive).",
    )
    parser.add_argument("--anchor-frame", type=int, default=300)
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--score-threshold", type=float, default=.32)
    parser.add_argument("--text-threshold", type=float, default=.25)
    parser.add_argument(
        "--query-mode", choices=("bare", "descriptive"), default="descriptive"
    )
    parser.add_argument(
        "--semantic-verifier", default="openai/clip-vit-base-patch32"
    )
    parser.add_argument("--no-semantic-verifier", action="store_true")
    parser.add_argument("--max-objects-per-camera", type=int, default=12)
    parser.add_argument("--validation-stride", type=int, default=150)
    parser.add_argument(
        "--adaptive-keyframes",
        type=int,
        default=4,
        help="Additional high-motion frames per camera beyond uniform validation frames.",
    )
    parser.add_argument("--min-keyframe-support", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector", default="IDEA-Research/grounding-dino-base")
    parser.add_argument(
        "--consensus-detector", default="IDEA-Research/grounding-dino-tiny"
    )
    parser.add_argument("--tracker", default="facebook/sam2.1-hiera-tiny")
    parser.add_argument(
        "--actions-npz", type=Path,
        help="Optional real-compatible 12D controller action stream aligned to video frames.",
    )
    parser.add_argument(
        "--proprio-npz", type=Path,
        help="Optional proprio array aligned to video frames; GT task labels are never read.",
    )
    args = parser.parse_args()

    if args.task_graph:
        task_payload = json.loads(args.task_graph.read_text())
        instruction = task_payload.get("instruction", args.instruction)
        task_graph = task_payload.get("task_graph", task_payload)
    else:
        instruction = args.instruction
        task_graph = {"nodes": [], "edges": []}
    if not instruction:
        raise ValueError("instruction is required in the task graph or --instruction")
    vocabulary = task_conditioned_vocabulary(instruction, task_graph, args.label)
    detector_id = args.detector
    tracker_id = args.tracker
    detector_processor = AutoProcessor.from_pretrained(detector_id, local_files_only=True)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        detector_id, local_files_only=True
    ).to(args.device).eval()
    if args.consensus_detector == detector_id:
        consensus_processor = detector_processor
        consensus_detector = detector
    else:
        consensus_processor = AutoProcessor.from_pretrained(
            args.consensus_detector, local_files_only=True
        )
        consensus_detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            args.consensus_detector, local_files_only=True
        ).to(args.device).eval()
    sam_processor = Sam2VideoProcessor.from_pretrained(tracker_id, local_files_only=True)
    tracking_dtype = (
        torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
    )
    sam = Sam2VideoModel.from_pretrained(
        tracker_id, local_files_only=True, dtype=tracking_dtype
    ).to(args.device).eval()
    semantic_verifier = None if args.no_semantic_verifier else ClipCropVerifier(
        args.semantic_verifier, args.device
    )

    cameras = args.camera or [
        "robot0_agentview_left",
        "robot0_agentview_right",
        "robot0_eye_in_hand",
    ]
    nodes, all_states, anchor_detections, rejected_detections = [], {}, {}, {}
    validation_frames_by_camera = {}
    frame_count, fps = None, None
    counters = Counter()
    for camera in cameras:
        frames, camera_fps = read_camera_episode(
            args.video_root, camera, args.episode
        )
        source_frame_count = len(frames)
        frame_end = min(
            source_frame_count,
            args.frame_end if args.frame_end is not None else source_frame_count,
        )
        if args.frame_start < 0 or args.frame_start >= frame_end:
            raise ValueError(
                f"invalid frame range {args.frame_start}:{args.frame_end} "
                f"for {source_frame_count} frames"
            )
        frames = frames[args.frame_start:frame_end]
        frame_count, fps = len(frames), camera_fps
        local_anchor_frame = min(
            len(frames) - 1, max(0, args.anchor_frame - args.frame_start)
        )
        validation_frames = select_adaptive_keyframes(
            frames,
            args.validation_stride,
            anchor_frame=local_anchor_frame,
            max_motion_frames=args.adaptive_keyframes,
        )
        validation_frames_by_camera[camera] = validation_frames
        keyframe_detections = []
        ensemble_rejected = {}
        for index in validation_frames:
            primary = ground_frame_hierarchical(
                frames[index], vocabulary, detector_processor, detector,
                args.score_threshold, args.text_threshold, args.query_mode,
                semantic_verifier,
            )
            secondary = (
                primary
                if args.consensus_detector == args.detector
                else ground_frame_hierarchical(
                    frames[index], vocabulary, consensus_processor,
                    consensus_detector, args.score_threshold, args.text_threshold,
                    args.query_mode,
                    semantic_verifier,
                )
            )
            fused, rejected_at_frame = cross_model_consensus(primary, secondary)
            keyframe_detections.append((index, fused))
            ensemble_rejected[str(index)] = rejected_at_frame
        detections, rejected = discover_keyframe_tracklets(
            keyframe_detections, args.min_keyframe_support
        )
        detections = select_graph_detections(
            detections, args.max_objects_per_camera
        )
        anchor_detections[camera] = detections
        rejected_detections[camera] = {
            "ensemble_by_frame": ensemble_rejected,
            "temporal": rejected,
        }
        if not detections:
            print(f"{camera}: no detections; skipped")
            continue
        print(f"{camera}: {[(item['label'], item['score']) for item in detections]}")
        camera_states = track_with_sam2_multi_anchor(
            frames, detections, sam_processor, sam
        )
        for local_id, detection in enumerate(detections, start=1):
            counters[(camera, detection["label"])] += 1
            node_id = (
                f"obs/{camera}/{slug(detection['label'])}/"
                f"{counters[(camera, detection['label'])]:02d}"
            )
            nodes.append({
                "id": node_id,
                "type": "observed_object",
                "camera": camera,
                "label": detection["label"],
                "detector_score": detection["score"],
                "keyframe_support": detection["keyframe_support"],
                "anchor_frame": detection["anchor_frame"],
                "source_anchor_frame": (
                    detection["anchor_frame"] + args.frame_start
                ),
                "anchor_bbox_px": detection["bbox_px"],
                "semantic_status": detection.get("semantic_status", "direct_detection"),
                "task_grounding_eligible": detection.get(
                    "task_grounding_eligible", True
                ),
                "parent_anchor_bbox_px": detection.get("parent_bbox_px"),
                "bbox_parent_norm": detection.get("bbox_parent_norm"),
                "temporal_clip_support": detection.get("temporal_clip_support"),
                "temporal_clip_mean": detection.get("temporal_clip_mean"),
                "temporal_clip_max": detection.get("temporal_clip_max"),
                "original_label": detection.get("original_label"),
                "source": "grounding_dino+sam2_mask_track",
            })
            all_states[node_id] = {
                frame: camera_states[frame].get(local_id, {
                    "visible": False, "bbox": None, "mask_area": 0.0, "confidence": 0.0
                })
                for frame in range(len(frames))
            }
        del frames, camera_states
        torch.cuda.empty_cache()

    native_actions = native_proprio = None
    staged_actions_path = staged_proprio_path = None
    if (
        (args.video_root / "meta" / "info.json").exists()
        and args.actions_npz is None
        and args.proprio_npz is None
    ):
        native_actions, native_proprio = read_episode_control(
            args.video_root, args.episode
        )
    elif (
        (args.video_root / "staging_manifest.json").exists()
        and args.actions_npz is None
        and args.proprio_npz is None
    ):
        staging = json.loads(
            (args.video_root / "staging_manifest.json").read_text()
        )
        staged_actions_path = Path(staging["actions_npz"])
        staged_proprio_path = Path(staging["proprio_npz"])
    control_states = load_control_evidence(
        frame_count or 0,
        args.actions_npz or staged_actions_path,
        args.proprio_npz or staged_proprio_path,
        actions=native_actions,
        proprio=native_proprio,
        frame_offset=args.frame_start,
    )
    node_by_id = {node["id"]: node for node in nodes}
    graph_frames = []
    previous_edges = set()
    for frame in range(frame_count or 0):
        states = [{"id": node_id, **track[frame]} for node_id, track in all_states.items()]
        relational_states = [
            state for state in states
            if state["visible"] and state["bbox"] is not None
        ]
        edges = spatial_relations(relational_states, node_by_id)
        edge_set = {tuple(edge) for edge in edges}
        graph_frames.append({
            "frame": frame,
            "source_frame": frame + args.frame_start,
            "time_sec": round(
                (frame + args.frame_start) / (fps or 1), 4
            ),
            "node_states": states,
            "edges": edges,
            "edge_delta": {
                "added": [list(edge) for edge in sorted(edge_set - previous_edges)],
                "removed": [list(edge) for edge in sorted(previous_edges - edge_set)],
            },
            "control_state": control_states[frame],
        })
        previous_edges = edge_set

    output = {
        "format": "graph_world_model.grounded_sam2_episode.v1",
        "episode": args.episode,
        "instruction": instruction,
        "frame_count": frame_count,
        "fps": fps,
        "cameras": cameras,
        "vocabulary": vocabulary,
        "query_mode": args.query_mode,
        "detection_queries": detection_queries(
            vocabulary, descriptive=args.query_mode == "descriptive"
        )[0],
        "graph": {"persistent_nodes": nodes, "frames": graph_frames},
        "provenance": {
            "detector": detector_id,
            "consensus_detector": args.consensus_detector,
            "tracker": tracker_id,
            "semantic_verifier": (
                None if args.no_semantic_verifier else args.semantic_verifier
            ),
            "anchor_frames": sorted({
                node["anchor_frame"] for node in nodes
            }),
            "validation_frames": validation_frames_by_camera,
            "adaptive_keyframes_per_camera": args.adaptive_keyframes,
            "source_frame_range": [
                args.frame_start,
                args.frame_start + (frame_count or 0),
            ],
            "anchor_detections": anchor_detections,
            "rejected_anchor_detections": rejected_detections,
            "simulator_identifiers_used_as_input": False,
            "control_evidence": {
                "actions_npz": str(args.actions_npz) if args.actions_npz else None,
                "proprio_npz": str(args.proprio_npz) if args.proprio_npz else None,
                "native_lerobot_v3": native_actions is not None,
                "staged_lerobot_v3": staged_actions_path is not None,
                "gt_holding_near_stage_used": False,
            },
            "perception_bootstrap": (
                "task_graph" if args.task_graph else "instruction_only"
            ),
            "known_limitations": [
                "Detection is sampled at keyframes; very brief objects between samples can be missed.",
                "Cross-camera identity fusion is applied in the downstream fused-scene stage.",
                "Relations remain 2-D and camera-local.",
                "Descriptive query expansion improves recall but must be benchmarked per detector.",
            ],
        },
    }
    output = add_track_dynamics(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")))
    print(f"wrote {args.output}: {len(nodes)} nodes x {frame_count} frames")


if __name__ == "__main__":
    main()
