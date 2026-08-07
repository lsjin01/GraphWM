#!/usr/bin/env python3
"""Build portable Observation + Scene-Task Graph RoboCasa WM caches."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from graph_world_model.data.goal_waypoint import subtask_goal_indices
from graph_world_model.data.lerobot_v3 import read_episode_control
from graph_world_model.scripts_compat import encode_texts


SCENE_TYPES = {"scene": 0, "agent": 1, "object": 2, "fixture": 3, "part": 4}
TASK_TYPES = {"instruction": 0, "activity": 1, "composite": 2, "atomic": 3, "primitive": 4}
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
REQUIRED_CACHE_KEYS = {
    "observation_tokens", "instruction_tokens", "scene_nodes", "scene_adj",
    "scene_types", "scene_mask", "task_static_nodes", "task_status",
    "task_adj", "task_types", "task_mask", "grounding", "target_index",
    "target_valid",
}


def valid_cache(path: Path) -> bool:
    """Return true only for a complete, readable episode cache."""
    if not path.exists():
        return False
    try:
        with np.load(path) as cache:
            if not REQUIRED_CACHE_KEYS.issubset(cache.files):
                return False
            frames = cache["observation_tokens"].shape[0]
            return (
                frames > 0
                and cache["scene_nodes"].shape[0] == frames
                and cache["task_status"].shape[0] == frames
                and cache["target_index"].shape == (frames,)
            )
    except (OSError, ValueError, EOFError):
        return False


def atomic_savez(path: Path, **arrays) -> None:
    """Prevent interrupted or concurrent jobs from exposing partial NPZ files."""
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary)
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_json(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def descendants(nodes: list[dict], edges: list[list[str]]) -> dict[str, set[str]]:
    children: dict[str, set[str]] = {node["id"]: set() for node in nodes}
    for source, target, relation in edges:
        if relation == "decomposes_to":
            children[source].add(target)
    result = {}
    for node in children:
        pending, found = list(children[node]), set()
        while pending:
            child = pending.pop()
            if child in found:
                continue
            found.add(child); pending.extend(children.get(child, ()))
        result[node] = found
    return result


def task_states(doc: dict, text_features: np.ndarray, max_nodes: int) -> tuple[np.ndarray, ...]:
    nodes, edges, frames = doc["task_graph"]["nodes"], doc["task_graph"]["edges"], doc["frames"]
    count, actual = len(frames), len(nodes)
    if actual > max_nodes:
        raise ValueError(f"task graph has {actual} nodes, max is {max_nodes}")
    static = np.zeros((max_nodes, text_features.shape[1] + 1), np.float16)
    static[:actual, :text_features.shape[1]] = text_features.astype(np.float16)
    status_features = np.zeros((count, max_nodes, 4), np.float16)
    types = np.zeros(max_nodes, np.int64); mask = np.zeros(max_nodes, bool); mask[:actual] = True
    adjacency = np.zeros((max_nodes, max_nodes), bool); np.fill_diagonal(adjacency, True)
    index = {node["id"]: i for i, node in enumerate(nodes)}
    for i, node in enumerate(nodes):
        types[i] = TASK_TYPES[node["kind"]]
        static[i, -1] = float(node.get("level", 0)) / 4.0
    for source, target, _ in edges:
        adjacency[index[source], index[target]] = True
    child_map = descendants(nodes, edges)
    primitive = {node["id"] for node in nodes if node["kind"] == "primitive"}
    status_index = {"pending": 0, "active": 1, "completed": 2, "skipped": 3}
    for t, frame in enumerate(frames):
        primitive_states = frame.get("task_states", {})
        for node in nodes:
            relevant = ({node["id"]} if node["id"] in primitive else child_map[node["id"]] & primitive)
            states = [primitive_states.get(x, "pending") for x in relevant]
            if any(x == "active" for x in states): status = "active"
            elif states and all(x in ("completed", "skipped") for x in states): status = "completed"
            else: status = "pending"
            status_features[t, index[node["id"]], status_index[status]] = 1.0
    return static, status_features, adjacency, types, mask


def scene_arrays(scene_cache: dict[str, np.ndarray], max_nodes: int) -> tuple[np.ndarray, ...]:
    raw = scene_cache["scene_nodes"].copy()
    raw[..., 6] = 0.0  # remove dataset-local node ordering feature
    count, actual, dim = raw.shape
    if actual > max_nodes: raise ValueError(f"scene graph has {actual} nodes, max is {max_nodes}")
    nodes = np.zeros((count, max_nodes, dim), np.float32); nodes[:, :actual] = raw
    adj = np.zeros((count, max_nodes, max_nodes), bool)
    adj[:, :actual, :actual] = scene_cache["scene_adj"].astype(bool)
    types = np.zeros(max_nodes, np.int64); types[:actual] = raw[0, :, :5].argmax(-1)
    mask = np.zeros(max_nodes, bool); mask[:actual] = True
    return nodes, adj, types, mask


def make_visual_encoder(device: torch.device):
    from torchvision.models import resnet18
    model = resnet18(weights=None)
    state = torch.load("/home/ubuntu/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth", map_location="cpu")
    model.load_state_dict(state); model.fc = nn.Identity(); model.eval().to(device)
    return model


@torch.inference_mode()
def visual_tokens(model, decoded_root: Path, episode: int, frames: int, device, batch_size: int):
    from torchvision.transforms.functional import normalize
    outputs = []
    for camera in CAMERAS:
        path = decoded_root / "videos/chunk-000" / f"observation.images.{camera}" / f"episode_{episode:06d}.npy"
        images = np.load(path, mmap_mode="r")
        camera_out = []
        for start in range(0, frames, batch_size):
            x = torch.from_numpy(np.asarray(images[start:start + batch_size])).to(device)
            x = x.permute(0, 3, 1, 2).float().div_(255).contiguous()
            x = torch.nn.functional.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
            x = normalize(x, [0.485, .456, .406], [.229, .224, .225])
            camera_out.append(model(x).cpu().half().numpy())
        outputs.append(np.concatenate(camera_out))
    return np.stack(outputs, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--scene-cache-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--decoded-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-scene-nodes", type=int, default=32)
    parser.add_argument("--max-task-nodes", type=int, default=32)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(); args.output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device); visual_model = make_visual_encoder(device)
    paths = sorted(args.graph_root.glob("episode_*.graph_gt.json.gz"))
    paths = [p for i, p in enumerate(paths) if i % args.num_shards == args.shard_index]
    if args.limit is not None: paths = paths[:args.limit]
    for path in paths:
        doc = load_json(path); episode = int(doc["episode"])
        output = args.output_root / f"episode_{episode:06d}.npz"
        if valid_cache(output):
            continue
        with np.load(args.scene_cache_root / f"episode_{episode:06d}.npz") as x:
            scene_cache = {k: x[k] for k in x.files}
        scene_nodes, scene_adj, scene_types, scene_mask = scene_arrays(scene_cache, args.max_scene_nodes)
        labels = [node["label"] for node in doc["task_graph"]["nodes"]]
        task_text, instruction = encode_texts(labels, [doc["instruction"]], device)
        task_static, task_status, task_adj, task_types, task_mask = task_states(
            doc, task_text, args.max_task_nodes)
        grounding = np.zeros((args.max_scene_nodes, args.max_task_nodes), bool)
        scene_index = {n["id"]: i for i, n in enumerate(doc["scene_graph"]["nodes"])}
        task_index = {n["id"]: i for i, n in enumerate(doc["task_graph"]["nodes"])}
        for task_id, scene_id, _ in doc["task_scene_grounding"]:
            grounding[scene_index[scene_id], task_index[task_id]] = True
        _, proprio = read_episode_control(args.dataset_root, episode)
        visual = visual_tokens(visual_model, args.decoded_root, episode, len(doc["frames"]), device, args.batch_size)
        proprio_token = np.zeros((len(proprio), 1, 512), np.float16)
        proprio_token[:, 0, :proprio.shape[1]] = proprio.astype(np.float16)
        observation = np.concatenate((visual, proprio_token), axis=1)
        active = scene_cache["active_task"]; targets, valid = subtask_goal_indices(active)
        atomic_savez(output, observation_tokens=observation,
            instruction_tokens=instruction.astype(np.float16), scene_nodes=scene_nodes,
            scene_adj=scene_adj, scene_types=scene_types, scene_mask=scene_mask,
            task_static_nodes=task_static, task_status=task_status,
            task_adj=task_adj, task_types=task_types, task_mask=task_mask,
            grounding=grounding, target_index=targets, target_valid=valid)
        print(f"cached episode {episode}: {len(doc['frames'])} frames -> {output}", flush=True)


if __name__ == "__main__": main()
