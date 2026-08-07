"""Oracle scene-task graph tensors and graph-token fusion for GR00T.

The adapter deliberately keeps the simulator-only graph extraction outside the
policy.  Training/evaluation samples receive an already aligned graph at time t;
the encoder turns its nodes, typed edges, task state, and grounding links into
tokens that the unchanged GR00T action head can cross-attend to.
"""

from __future__ import annotations

import gzip
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature


SCENE_KINDS = {"scene": 1, "agent": 2, "object": 3, "fixture": 4, "part": 5}
TASK_KINDS = {"instruction": 1, "activity": 2, "composite": 3, "atomic": 4, "primitive": 5}
TASK_STATES = {"pending": 1, "active": 2, "completed": 3}
SCENE_EDGE_TYPES = {
    "contains": 1,
    "has_part": 2,
    "temporally_contains": 3,
    "holds": 4,
    "held_by": 4,
    "supports": 5,
    "on": 5,
    "aligned_under": 6,
    "under": 6,
    "activates": 7,
    "controls": 8,
    "near": 9,
    "contact": 10,
}
TASK_EDGE_TYPES = {"decomposes_to": 1, "precedes": 2}


@dataclass(frozen=True)
class OracleGraphShape:
    max_scene_nodes: int = 8
    max_task_nodes: int = 9
    scene_feature_dim: int = 11
    task_feature_dim: int = 6


def _edge_type(name: str, table: dict[str, int], fallback: int) -> int:
    if name in table:
        return table[name]
    # Preserve unknown relations instead of silently dropping them.
    return fallback


def load_oracle_graph_frame(
    graph_path: str | Path | dict[str, Any],
    frame_index: int,
    shape: OracleGraphShape = OracleGraphShape(),
) -> dict[str, np.ndarray]:
    """Load one aligned frame from a hierarchical graph-GT episode."""
    if isinstance(graph_path, dict):
        graph = graph_path
        source_name = "<in-memory graph>"
    else:
        with gzip.open(graph_path, "rt") as stream:
            graph = json.load(stream)
        source_name = str(graph_path)

    frames = graph["frames"]
    if not frames:
        raise ValueError(f"No frames in {source_name}")
    frame = frames[min(max(int(frame_index), 0), len(frames) - 1)]
    scene_nodes = graph["scene_graph"]["nodes"]
    task_nodes = graph["task_graph"]["nodes"]
    if len(scene_nodes) > shape.max_scene_nodes or len(task_nodes) > shape.max_task_nodes:
        raise ValueError(
            f"Graph exceeds configured capacity: scene={len(scene_nodes)}, task={len(task_nodes)}"
        )

    scene_ids = [node["id"] for node in scene_nodes]
    task_ids = [node["id"] for node in task_nodes]
    scene_index = {node_id: i for i, node_id in enumerate(scene_ids)}
    task_index = {node_id: i for i, node_id in enumerate(task_ids)}

    scene_features = np.zeros((shape.max_scene_nodes, shape.scene_feature_dim), np.float32)
    scene_mask = np.zeros(shape.max_scene_nodes, np.float32)
    node_state = frame.get("node_state", {})
    for i, node in enumerate(scene_nodes):
        state = node_state.get(node["id"], {})
        position = state.get("position", [0.0, 0.0, 0.0])
        quaternion = state.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        scene_features[i] = np.asarray(
            [
                SCENE_KINDS.get(node.get("kind", ""), 0),
                node.get("level", 0),
                *position[:3],
                *quaternion[:4],
                float(bool(state)),
                float(node["id"] == "entity/robot"),
            ],
            dtype=np.float32,
        )
        scene_mask[i] = 1.0

    task_features = np.zeros((shape.max_task_nodes, shape.task_feature_dim), np.float32)
    task_mask = np.zeros(shape.max_task_nodes, np.float32)
    task_states = frame.get("task_states", {})
    active_task = frame.get("active_task")
    for i, node in enumerate(task_nodes):
        state_name = task_states.get(node["id"], "pending")
        is_active_leaf = node["id"] == active_task
        # Ancestors of the active primitive are marked by propagating over hierarchy below.
        task_features[i] = np.asarray(
            [
                TASK_KINDS.get(node.get("kind", ""), 0),
                node.get("level", 0),
                TASK_STATES.get(state_name, 0),
                float(is_active_leaf),
                float(state_name == "completed"),
                float(state_name == "pending"),
            ],
            dtype=np.float32,
        )
        task_mask[i] = 1.0

    task_edges = np.zeros((shape.max_task_nodes, shape.max_task_nodes), np.int64)
    parents: dict[str, str] = {}
    for source, target, relation in graph["task_graph"]["edges"]:
        if source in task_index and target in task_index:
            task_edges[task_index[source], task_index[target]] = _edge_type(
                relation, TASK_EDGE_TYPES, 3
            )
            if relation == "decomposes_to":
                parents[target] = source
    cursor = active_task
    while cursor in parents:
        cursor = parents[cursor]
        task_features[task_index[cursor], 3] = 1.0

    scene_edges = np.zeros((shape.max_scene_nodes, shape.max_scene_nodes), np.int64)
    for source, target, relation in (
        graph["scene_graph"].get("static_edges", []) + frame.get("dynamic_edges", [])
    ):
        if source in scene_index and target in scene_index:
            scene_edges[scene_index[source], scene_index[target]] = _edge_type(
                relation, SCENE_EDGE_TYPES, 10
            )

    grounding = np.zeros((shape.max_scene_nodes, shape.max_task_nodes), np.float32)
    for task_id, scene_id, _ in graph.get("task_scene_grounding", []):
        if task_id in task_index and scene_id in scene_index:
            grounding[scene_index[scene_id], task_index[task_id]] = 1.0

    return {
        "oracle_scene_features": scene_features,
        "oracle_scene_mask": scene_mask,
        "oracle_scene_edges": scene_edges,
        "oracle_task_features": task_features,
        "oracle_task_mask": task_mask,
        "oracle_task_edges": task_edges,
        "oracle_grounding": grounding,
    }


class OracleGraphDatasetMixin:
    """Mixin for a GR00T LeRobot dataset with aligned oracle graph tensors."""

    graph_root: Path
    graph_cache_root: Path | None
    graph_shape: OracleGraphShape
    _graph_episode_cache: OrderedDict

    def configure_oracle_graphs(
        self,
        graph_root: str | Path,
        graph_cache_root: str | Path | None = None,
        graph_shape: OracleGraphShape = OracleGraphShape(),
    ) -> None:
        self.graph_root = Path(graph_root)
        self.graph_cache_root = Path(graph_cache_root) if graph_cache_root else None
        self.graph_shape = graph_shape
        self._graph_episode_cache = OrderedDict()

    def _cached_graph_frame(self, episode_index: int, frame_index: int) -> dict[str, np.ndarray]:
        assert self.graph_cache_root is not None
        if episode_index not in self._graph_episode_cache:
            cache_path = self.graph_cache_root / f"episode_{episode_index:06d}.npz"
            archive = np.load(cache_path)
            self._graph_episode_cache[episode_index] = {
                key: archive[key] for key in archive.files
            }
            archive.close()
            # Each worker normally samples nearby frames; bound worst-case worker RAM.
            while len(self._graph_episode_cache) > 4:
                self._graph_episode_cache.popitem(last=False)
        episode = self._graph_episode_cache[episode_index]
        self._graph_episode_cache.move_to_end(episode_index)
        return {key: value[min(frame_index, len(value) - 1)] for key, value in episode.items()}

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = super().__getitem__(index)
        episode_index, frame_index = self.all_steps[index]
        if self.graph_cache_root is not None:
            graph = self._cached_graph_frame(int(episode_index), int(frame_index))
        else:
            graph_path = self.graph_root / f"episode_{int(episode_index):06d}.graph_gt.json.gz"
            graph = load_oracle_graph_frame(graph_path, int(frame_index), self.graph_shape)
        sample.update(graph)
        return sample


class TypedGraphLayer(nn.Module):
    def __init__(self, hidden_size: int, edge_types: int):
        super().__init__()
        self.edge_embedding = nn.Embedding(edge_types + 1, hidden_size, padding_idx=0)
        self.message = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )

    def forward(self, nodes: torch.Tensor, edges: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        adjacency = edges.ne(0).to(nodes.dtype)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        neighbour = torch.einsum("bij,bjd->bid", adjacency, self.message(nodes)) / degree
        relation = self.edge_embedding(edges).sum(dim=2) / degree
        hidden = self.norm(nodes + neighbour + relation)
        return (hidden + self.ffn(hidden)) * mask.unsqueeze(-1)


class OracleSceneTaskGraphEncoder(nn.Module):
    """Encode a complete hierarchical graph into a fixed number of GR00T tokens."""

    def __init__(
        self,
        output_dim: int = 2048,
        hidden_size: int = 512,
        num_graph_tokens: int = 8,
        shape: OracleGraphShape = OracleGraphShape(),
    ):
        super().__init__()
        self.shape = shape
        self.num_graph_tokens = num_graph_tokens
        self.scene_input = nn.Linear(shape.scene_feature_dim, hidden_size)
        self.task_input = nn.Linear(shape.task_feature_dim, hidden_size)
        self.scene_slots = nn.Embedding(shape.max_scene_nodes, hidden_size)
        self.task_slots = nn.Embedding(shape.max_task_nodes, hidden_size)
        self.scene_layer = TypedGraphLayer(hidden_size, edge_types=10)
        self.task_layer = TypedGraphLayer(hidden_size, edge_types=3)
        self.scene_from_task = nn.Linear(hidden_size, hidden_size, bias=False)
        self.task_from_scene = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_norm_scene = nn.LayerNorm(hidden_size)
        self.cross_norm_task = nn.LayerNorm(hidden_size)
        self.queries = nn.Parameter(torch.randn(num_graph_tokens, hidden_size) * 0.02)
        self.pool = nn.MultiheadAttention(hidden_size, num_heads=8, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, output_dim))

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        scene_x = inputs["oracle_scene_features"]
        task_x = inputs["oracle_task_features"]
        scene_mask = inputs["oracle_scene_mask"].bool()
        task_mask = inputs["oracle_task_mask"].bool()
        device = scene_x.device
        scene = self.scene_input(scene_x) + self.scene_slots(
            torch.arange(self.shape.max_scene_nodes, device=device)
        )
        task = self.task_input(task_x) + self.task_slots(
            torch.arange(self.shape.max_task_nodes, device=device)
        )
        scene = self.scene_layer(scene, inputs["oracle_scene_edges"].long(), scene_mask)
        task = self.task_layer(task, inputs["oracle_task_edges"].long(), task_mask)

        grounding = inputs["oracle_grounding"].to(scene.dtype)
        scene_degree = grounding.sum(dim=2, keepdim=True).clamp_min(1.0)
        task_degree = grounding.sum(dim=1, keepdim=False).unsqueeze(-1).clamp_min(1.0)
        scene_msg = torch.einsum("bst,btd->bsd", grounding, self.task_from_scene(task))
        task_msg = torch.einsum("bst,bsd->btd", grounding, self.scene_from_task(scene))
        scene = self.cross_norm_scene(scene + scene_msg / scene_degree) * scene_mask.unsqueeze(-1)
        task = self.cross_norm_task(task + task_msg / task_degree) * task_mask.unsqueeze(-1)

        memory = torch.cat([scene, task], dim=1)
        memory_mask = torch.cat([scene_mask, task_mask], dim=1)
        queries = self.queries.unsqueeze(0).expand(scene.shape[0], -1, -1)
        pooled, _ = self.pool(
            queries, memory, memory, key_padding_mask=~memory_mask, need_weights=False
        )
        return self.output(pooled)


class GR00TOracleGraphAdapter(nn.Module):
    """Wrap a GR00T-N1.5 policy and append oracle graph tokens to Eagle tokens."""

    def __init__(self, base_model: nn.Module, graph_encoder: OracleSceneTaskGraphEncoder | None = None):
        super().__init__()
        self.base_model = base_model
        self.graph_encoder = graph_encoder or OracleSceneTaskGraphEncoder()
        self.config = base_model.config

    def _augment(self, backbone_outputs: BatchFeature, inputs: dict[str, torch.Tensor]) -> BatchFeature:
        device = backbone_outputs.backbone_features.device
        graph_inputs = {
            key: value.to(device)
            for key, value in inputs.items()
            if key.startswith("oracle_") and isinstance(value, torch.Tensor)
        }
        graph_tokens = self.graph_encoder(graph_inputs).to(
            device=device, dtype=backbone_outputs.backbone_features.dtype
        )
        graph_mask = torch.ones(
            graph_tokens.shape[:2],
            dtype=backbone_outputs.backbone_attention_mask.dtype,
            device=backbone_outputs.backbone_attention_mask.device,
        )
        backbone_outputs.backbone_features = torch.cat(
            [backbone_outputs.backbone_features, graph_tokens], dim=1
        )
        backbone_outputs.backbone_attention_mask = torch.cat(
            [backbone_outputs.backbone_attention_mask, graph_mask], dim=1
        )
        return backbone_outputs

    def forward(self, inputs: dict[str, torch.Tensor]) -> BatchFeature:
        backbone_inputs, action_inputs = self.base_model.prepare_input(inputs)
        backbone_outputs = self._augment(self.base_model.backbone(backbone_inputs), inputs)
        outputs = self.base_model.action_head(backbone_outputs, action_inputs)
        self.base_model.validate_data(outputs, backbone_outputs, is_training=True)
        return outputs

    def get_action(self, inputs: dict[str, torch.Tensor]) -> BatchFeature:
        backbone_inputs, action_inputs = self.base_model.prepare_input(inputs)
        backbone_outputs = self._augment(self.base_model.backbone(backbone_inputs), inputs)
        outputs = self.base_model.action_head.get_action(backbone_outputs, action_inputs)
        self.base_model.validate_data(outputs, backbone_outputs, is_training=False)
        return outputs


try:
    from gr00t.model.gr00t_n1 import GR00T_N1_5
except ImportError:  # Keep graph encoding usable without the optional GR00T checkout.
    GR00T_N1_5 = None


if GR00T_N1_5 is not None:

    class GR00T_N1_5_OracleGraph(GR00T_N1_5):
        """Checkpoint-compatible GR00T subclass with an attached graph encoder."""

        def __init__(self, config, local_model_path: str):
            super().__init__(config, local_model_path)
            graph_cfg = getattr(config, "oracle_graph_cfg", {})
            self.graph_encoder = OracleSceneTaskGraphEncoder(
                output_dim=graph_cfg.get("output_dim", 2048),
                hidden_size=graph_cfg.get("hidden_size", 512),
                num_graph_tokens=graph_cfg.get("num_graph_tokens", 8),
            )
            config.oracle_graph_cfg = {
                "hidden_size": graph_cfg.get("hidden_size", 512),
                "num_graph_tokens": graph_cfg.get("num_graph_tokens", 8),
                "output_dim": graph_cfg.get("output_dim", 2048),
            }

        def _augment(self, backbone_outputs: BatchFeature, inputs: dict) -> BatchFeature:
            device = backbone_outputs.backbone_features.device
            graph_inputs = {
                key: value.to(device)
                for key, value in inputs.items()
                if key.startswith("oracle_") and isinstance(value, torch.Tensor)
            }
            graph_tokens = self.graph_encoder(graph_inputs).to(
                device=device, dtype=backbone_outputs.backbone_features.dtype
            )
            graph_mask = torch.ones(
                graph_tokens.shape[:2],
                dtype=backbone_outputs.backbone_attention_mask.dtype,
                device=backbone_outputs.backbone_attention_mask.device,
            )
            backbone_outputs.backbone_features = torch.cat(
                [backbone_outputs.backbone_features, graph_tokens], dim=1
            )
            backbone_outputs.backbone_attention_mask = torch.cat(
                [backbone_outputs.backbone_attention_mask, graph_mask], dim=1
            )
            return backbone_outputs

        def forward(self, inputs: dict) -> BatchFeature:
            backbone_inputs, action_inputs = self.prepare_input(inputs)
            backbone_outputs = self._augment(self.backbone(backbone_inputs), inputs)
            outputs = self.action_head(backbone_outputs, action_inputs)
            self.validate_data(outputs, backbone_outputs, is_training=True)
            return outputs

        def get_action(self, inputs: dict) -> BatchFeature:
            backbone_inputs, action_inputs = self.prepare_input(inputs)
            backbone_outputs = self._augment(self.backbone(backbone_inputs), inputs)
            outputs = self.action_head.get_action(backbone_outputs, action_inputs)
            self.validate_data(outputs, backbone_outputs, is_training=False)
            return outputs
