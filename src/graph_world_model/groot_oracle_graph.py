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
        temporal_offset: int = 0,
    ) -> None:
        self.graph_root = Path(graph_root)
        self.graph_cache_root = Path(graph_cache_root) if graph_cache_root else None
        self.graph_shape = graph_shape
        self.temporal_offset = max(0, int(temporal_offset))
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
        if self.temporal_offset:
            previous_frame = max(0, int(frame_index) - self.temporal_offset)
            if self.graph_cache_root is not None:
                previous = self._cached_graph_frame(int(episode_index), previous_frame)
            else:
                previous = load_oracle_graph_frame(
                    graph_path, previous_frame, self.graph_shape
                )
            sample.update({
                key.replace("oracle_", "oracle_prev_", 1): value
                for key, value in previous.items()
            })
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


class TypedNodeGraphEncoder(nn.Module):
    """Preserve scene/task node identity as typed GR00T graph tokens.

    Both ablation variants instantiate the same modules and expose the same 17
    token positions. ``typed_nodes`` feeds zero adjacency/grounding through the
    stack, while ``typed_relational`` enables aligned edges and grounding. A
    zero-initialized scalar gate starts from the pretrained no-graph behavior.
    """

    preserves_node_tokens = True

    def __init__(
        self,
        output_dim: int = 2048,
        hidden_size: int = 512,
        use_relations: bool = False,
        shape: OracleGraphShape = OracleGraphShape(),
    ):
        super().__init__()
        self.shape = shape
        self.use_relations = use_relations
        self.num_graph_tokens = shape.max_scene_nodes + shape.max_task_nodes
        self.scene_kind = nn.Embedding(max(SCENE_KINDS.values()) + 1, hidden_size)
        self.scene_level = nn.Embedding(16, hidden_size)
        self.scene_pose = nn.Sequential(
            nn.Linear(7, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size)
        )
        self.scene_flags = nn.Linear(2, hidden_size, bias=False)
        self.scene_slots = nn.Embedding(shape.max_scene_nodes, hidden_size)
        self.scene_input_norm = nn.LayerNorm(hidden_size)
        self.task_kind = nn.Embedding(max(TASK_KINDS.values()) + 1, hidden_size)
        self.task_level = nn.Embedding(16, hidden_size)
        self.task_state = nn.Embedding(max(TASK_STATES.values()) + 1, hidden_size)
        self.task_flags = nn.Linear(3, hidden_size, bias=False)
        self.task_slots = nn.Embedding(shape.max_task_nodes, hidden_size)
        self.task_input_norm = nn.LayerNorm(hidden_size)
        # Both variants own the same modules, keeping parameter count matched.
        self.scene_layer = TypedGraphLayer(hidden_size, edge_types=10)
        self.task_layer = TypedGraphLayer(hidden_size, edge_types=3)
        self.scene_from_task = nn.Linear(hidden_size, hidden_size, bias=False)
        self.task_from_scene = nn.Linear(hidden_size, hidden_size, bias=False)
        self.cross_norm_scene = nn.LayerNorm(hidden_size)
        self.cross_norm_task = nn.LayerNorm(hidden_size)
        self.output = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, output_dim))
        self.graph_gate = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _indices(values: torch.Tensor, size: int) -> torch.Tensor:
        return values.long().clamp(0, size - 1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        scene_x = inputs["oracle_scene_features"]
        task_x = inputs["oracle_task_features"]
        scene_mask = inputs["oracle_scene_mask"].bool()
        task_mask = inputs["oracle_task_mask"].bool()
        device = scene_x.device
        scene = (
            self.scene_kind(self._indices(scene_x[..., 0], self.scene_kind.num_embeddings))
            + self.scene_level(self._indices(scene_x[..., 1], self.scene_level.num_embeddings))
            + self.scene_pose(scene_x[..., 2:9])
            + self.scene_flags(scene_x[..., 9:11])
            + self.scene_slots(torch.arange(self.shape.max_scene_nodes, device=device))
        )
        task = (
            self.task_kind(self._indices(task_x[..., 0], self.task_kind.num_embeddings))
            + self.task_level(self._indices(task_x[..., 1], self.task_level.num_embeddings))
            + self.task_state(self._indices(task_x[..., 2], self.task_state.num_embeddings))
            + self.task_flags(task_x[..., 3:6])
            + self.task_slots(torch.arange(self.shape.max_task_nodes, device=device))
        )
        scene = self.scene_input_norm(scene) * scene_mask.unsqueeze(-1)
        task = self.task_input_norm(task) * task_mask.unsqueeze(-1)
        scene_edges = inputs["oracle_scene_edges"].long()
        task_edges = inputs["oracle_task_edges"].long()
        grounding = inputs["oracle_grounding"].to(scene.dtype)
        if not self.use_relations:
            scene_edges = torch.zeros_like(scene_edges)
            task_edges = torch.zeros_like(task_edges)
            grounding = torch.zeros_like(grounding)
        scene = self.scene_layer(scene, scene_edges, scene_mask)
        task = self.task_layer(task, task_edges, task_mask)
        scene_degree = grounding.sum(dim=2, keepdim=True).clamp_min(1.0)
        task_degree = grounding.sum(dim=1).unsqueeze(-1).clamp_min(1.0)
        scene_msg = torch.einsum("bst,btd->bsd", grounding, self.task_from_scene(task))
        task_msg = torch.einsum("bst,bsd->btd", grounding, self.scene_from_task(scene))
        scene = self.cross_norm_scene(scene + scene_msg / scene_degree)
        task = self.cross_norm_task(task + task_msg / task_degree)
        scene = scene * scene_mask.unsqueeze(-1)
        task = task * task_mask.unsqueeze(-1)
        memory = torch.cat([scene, task], dim=1)
        memory_mask = torch.cat([scene_mask, task_mask], dim=1)
        tokens = self.output(memory) * torch.tanh(self.graph_gate)
        return tokens * memory_mask.unsqueeze(-1)


class GraphVariationEncoder(TypedNodeGraphEncoder):
    """Purpose-specific graph tokenizations for causal GR00T ablations."""

    preserves_node_tokens = False
    TOKEN_BUDGETS = {
        "symbolic_relational": 17,
        "relative_relational": 17,
        "relative_event": 12,
        "temporal_delta": 34,
        "active_frontier": 14,
        "dual_stream_gated": 12,
        "robust_relational": 8,
        "hierarchical_multiscale": 25,
    }
    VARIANTS = set(TOKEN_BUDGETS)

    def __init__(
        self,
        variant: str,
        output_dim: int = 2048,
        hidden_size: int = 512,
        shape: OracleGraphShape = OracleGraphShape(),
        dropout_probability: float = 0.15,
    ):
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown graph variation: {variant}")
        super().__init__(
            output_dim=output_dim,
            hidden_size=hidden_size,
            use_relations=True,
            shape=shape,
        )
        self.variant = variant
        self.num_graph_tokens = self.TOKEN_BUDGETS[variant]
        self.dropout_probability = float(dropout_probability)
        self.temporal_scene = nn.Linear(hidden_size, hidden_size, bias=False)
        self.temporal_task = nn.Linear(hidden_size, hidden_size, bias=False)
        self.scene_cross_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.task_cross_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.scene_stream = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.task_stream = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.output_gate_enabled = True
        if variant == "dual_stream_gated":
            self.scene_queries = nn.Parameter(torch.randn(8, hidden_size) * 0.02)
            self.task_queries = nn.Parameter(torch.randn(4, hidden_size) * 0.02)
            self.scene_pool = nn.MultiheadAttention(hidden_size, 8, batch_first=True)
            self.task_pool = nn.MultiheadAttention(hidden_size, 8, batch_first=True)
        if variant == "robust_relational":
            self.robust_queries = nn.Parameter(torch.randn(8, hidden_size) * 0.02)
            self.robust_pool = nn.MultiheadAttention(hidden_size, 8, batch_first=True)
        if variant == "hierarchical_multiscale":
            self.scene_hierarchy_layer = TypedGraphLayer(hidden_size, edge_types=10)
            self.task_hierarchy_layer = TypedGraphLayer(hidden_size, edge_types=3)
            self.scene_level_summary = nn.Embedding(3, hidden_size)
            self.task_level_summary = nn.Embedding(5, hidden_size)
        if variant == "relative_event":
            self.relative_queries = nn.Parameter(torch.randn(8, hidden_size) * 0.02)
            self.event_queries = nn.Parameter(torch.randn(4, hidden_size) * 0.02)
            self.relative_pool = nn.MultiheadAttention(hidden_size, 8, batch_first=True)
            self.event_pool = nn.MultiheadAttention(hidden_size, 8, batch_first=True)

    def _node_embeddings(
        self, inputs: dict[str, torch.Tensor], prefix: str = "oracle_"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        scene_x = inputs[f"{prefix}scene_features"]
        task_x = inputs[f"{prefix}task_features"]
        scene_mask = inputs[f"{prefix}scene_mask"].bool()
        task_mask = inputs[f"{prefix}task_mask"].bool()
        device = scene_x.device
        pose_features = scene_x[..., 2:9]
        if self.variant in {"relative_relational", "relative_event"}:
            robot = scene_x[..., 10:11] * scene_mask.unsqueeze(-1)
            robot_position = (scene_x[..., 2:5] * robot).sum(dim=1, keepdim=True) / robot.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            relative_position = scene_x[..., 2:5] - robot_position
            pose_features = torch.cat(
                [relative_position, torch.zeros_like(scene_x[..., 5:9])], dim=-1
            )
        pose = self.scene_pose(pose_features)
        if self.variant == "symbolic_relational":
            pose = pose * 0.0
        scene = (
            self.scene_kind(self._indices(scene_x[..., 0], self.scene_kind.num_embeddings))
            + self.scene_level(self._indices(scene_x[..., 1], self.scene_level.num_embeddings))
            + pose
            + self.scene_flags(scene_x[..., 9:11])
            + self.scene_slots(torch.arange(self.shape.max_scene_nodes, device=device))
        )
        task_state = self._indices(task_x[..., 2], self.task_state.num_embeddings)
        if self.variant == "robust_relational" and self.training:
            drop = torch.rand(task_state.shape, device=device) < self.dropout_probability
            task_state = task_state.masked_fill(drop & task_mask, 0)
        task = (
            self.task_kind(self._indices(task_x[..., 0], self.task_kind.num_embeddings))
            + self.task_level(self._indices(task_x[..., 1], self.task_level.num_embeddings))
            + self.task_state(task_state)
            + self.task_flags(task_x[..., 3:6])
            + self.task_slots(torch.arange(self.shape.max_task_nodes, device=device))
        )
        return (
            self.scene_input_norm(scene) * scene_mask.unsqueeze(-1),
            self.task_input_norm(task) * task_mask.unsqueeze(-1),
            scene_mask,
            task_mask,
        )

    def _relations(
        self,
        inputs: dict[str, torch.Tensor],
        scene: torch.Tensor,
        task: torch.Tensor,
        scene_mask: torch.Tensor,
        task_mask: torch.Tensor,
        prefix: str = "oracle_",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scene_edges = inputs[f"{prefix}scene_edges"].long()
        task_edges = inputs[f"{prefix}task_edges"].long()
        grounding = inputs[f"{prefix}grounding"].to(scene.dtype)
        if self.variant == "robust_relational" and self.training:
            scene_edges = scene_edges * (
                torch.rand(scene_edges.shape, device=scene.device) >= self.dropout_probability
            )
            task_edges = task_edges * (
                torch.rand(task_edges.shape, device=task.device) >= self.dropout_probability
            )
            grounding = grounding * (
                torch.rand(grounding.shape, device=scene.device) >= self.dropout_probability
            )
        scene = self.scene_layer(scene, scene_edges, scene_mask)
        task = self.task_layer(task, task_edges, task_mask)
        if self.variant == "hierarchical_multiscale":
            scene = self.scene_hierarchy_layer(scene, scene_edges, scene_mask)
            task = self.task_hierarchy_layer(task, task_edges, task_mask)
        scene_degree = grounding.sum(dim=2, keepdim=True).clamp_min(1.0)
        task_degree = grounding.sum(dim=1).unsqueeze(-1).clamp_min(1.0)
        scene_msg = torch.einsum("bst,btd->bsd", grounding, self.task_from_scene(task)) / scene_degree
        task_msg = torch.einsum("bst,bsd->btd", grounding, self.scene_from_task(scene)) / task_degree
        if self.variant == "dual_stream_gated":
            scene_gate = torch.sigmoid(self.scene_cross_gate(torch.cat([scene, scene_msg], dim=-1)))
            task_gate = torch.sigmoid(self.task_cross_gate(torch.cat([task, task_msg], dim=-1)))
            scene = self.cross_norm_scene(scene + scene_gate * scene_msg + self.scene_stream)
            task = self.cross_norm_task(task + task_gate * task_msg + self.task_stream)
        else:
            scene_gate = self.scene_cross_gate(torch.cat([scene, scene_msg], dim=-1)) * 0.0
            task_gate = self.task_cross_gate(torch.cat([task, task_msg], dim=-1)) * 0.0
            scene = self.cross_norm_scene(scene + scene_msg + scene_gate + self.scene_stream * 0.0)
            task = self.cross_norm_task(task + task_msg + task_gate + self.task_stream * 0.0)
        return scene * scene_mask.unsqueeze(-1), task * task_mask.unsqueeze(-1)

    def _frontier_mask(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        scene_mask = inputs["oracle_scene_mask"].bool()
        task_mask = inputs["oracle_task_mask"].bool()
        scene_x = inputs["oracle_scene_features"]
        task_x = inputs["oracle_task_features"]
        active = task_x[..., 3] > 0.5
        pending_primitive = (task_x[..., 0].long() == TASK_KINDS["primitive"]) & (
            task_x[..., 2].long() == TASK_STATES["pending"]
        )
        first_pending = torch.zeros_like(pending_primitive)
        has_pending = pending_primitive.any(dim=1)
        first_pending.scatter_(1, pending_primitive.float().argmax(dim=1, keepdim=True), True)
        first_pending &= has_pending.unsqueeze(1)
        task_keep = (active | first_pending) & task_mask
        grounding = inputs["oracle_grounding"].bool()
        grounded = (grounding & task_keep.unsqueeze(1)).any(dim=2)
        robot = scene_x[..., 10] > 0.5
        scene_edges = inputs["oracle_scene_edges"].ne(0)
        neighbours = (
            (scene_edges & grounded.unsqueeze(1)).any(dim=2)
            | (scene_edges & grounded.unsqueeze(2)).any(dim=1)
        )
        scene_keep = (grounded | neighbours | robot) & scene_mask
        return torch.cat([scene_keep, task_keep], dim=1)

    def token_mask(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        scene_mask = inputs["oracle_scene_mask"].bool()
        task_mask = inputs["oracle_task_mask"].bool()
        full = torch.cat([scene_mask, task_mask], dim=1)
        if self.variant in {"symbolic_relational", "relative_relational"}:
            return full
        if self.variant == "temporal_delta":
            previous = torch.cat(
                [inputs["oracle_prev_scene_mask"].bool(), inputs["oracle_prev_task_mask"].bool()],
                dim=1,
            )
            return torch.cat([full, full & previous], dim=1)
        if self.variant == "active_frontier":
            counts = self._frontier_mask(inputs).sum(dim=1).clamp_max(self.num_graph_tokens)
            positions = torch.arange(self.num_graph_tokens, device=full.device).unsqueeze(0)
            return positions < counts.unsqueeze(1)
        if self.variant == "hierarchical_multiscale":
            scene_levels = inputs["oracle_scene_features"][..., 1].long()
            task_levels = inputs["oracle_task_features"][..., 1].long()
            scene_summary_mask = torch.stack(
                [((scene_levels == level) & scene_mask).any(dim=1) for level in range(3)], dim=1
            )
            task_summary_mask = torch.stack(
                [((task_levels == level) & task_mask).any(dim=1) for level in range(5)], dim=1
            )
            return torch.cat([full, scene_summary_mask, task_summary_mask], dim=1)
        return torch.ones(
            full.shape[0], self.num_graph_tokens, dtype=torch.bool, device=full.device
        )

    def _pool(
        self,
        queries: torch.Tensor,
        pool: nn.MultiheadAttention,
        memory: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        query_batch = queries.unsqueeze(0).expand(memory.shape[0], -1, -1)
        pooled, _ = pool(
            query_batch, memory, memory, key_padding_mask=~mask, need_weights=False
        )
        return pooled

    @staticmethod
    def _level_summaries(
        memory: torch.Tensor,
        levels: torch.Tensor,
        mask: torch.Tensor,
        level_embedding: nn.Embedding,
    ) -> torch.Tensor:
        summaries = []
        for level in range(level_embedding.num_embeddings):
            selected = (levels.long() == level) & mask
            degree = selected.sum(dim=1, keepdim=True).clamp_min(1).to(memory.dtype)
            pooled = (memory * selected.unsqueeze(-1)).sum(dim=1) / degree
            summaries.append(pooled + level_embedding.weight[level])
        return torch.stack(summaries, dim=1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        scene, task, scene_mask, task_mask = self._node_embeddings(inputs)
        scene, task = self._relations(inputs, scene, task, scene_mask, task_mask)
        gate = torch.tanh(self.graph_gate) if self.output_gate_enabled else 1.0
        full_mask = torch.cat([scene_mask, task_mask], dim=1)
        memory = torch.cat([scene, task], dim=1)
        if self.variant in {"temporal_delta", "relative_event"}:
            previous_scene, previous_task, previous_scene_mask, previous_task_mask = self._node_embeddings(
                inputs, prefix="oracle_prev_"
            )
            previous_scene, previous_task = self._relations(
                inputs,
                previous_scene,
                previous_task,
                previous_scene_mask,
                previous_task_mask,
                prefix="oracle_prev_",
            )
            delta = torch.cat(
                [
                    self.temporal_scene(scene - previous_scene),
                    self.temporal_task(task - previous_task),
                ],
                dim=1,
            )
            if self.variant == "relative_event":
                state_tokens = self._pool(
                    self.relative_queries, self.relative_pool, memory, full_mask
                )
                event_tokens = self._pool(
                    self.event_queries, self.event_pool, delta, full_mask
                )
                tokens = self.output(torch.cat([state_tokens, event_tokens], dim=1)) * gate
            else:
                tokens = torch.cat([self.output(memory), self.output(delta)], dim=1) * gate
        else:
            memory = memory + torch.cat(
                [self.temporal_scene(scene) * 0.0, self.temporal_task(task) * 0.0], dim=1
            )
            if self.variant == "active_frontier":
                keep = self._frontier_mask(inputs)
                positions = torch.arange(memory.shape[1], device=memory.device).unsqueeze(0)
                order = torch.argsort((~keep).long() * memory.shape[1] + positions, dim=1)
                order = order[:, : self.num_graph_tokens]
                memory = torch.gather(
                    memory, 1, order.unsqueeze(-1).expand(-1, -1, memory.shape[-1])
                )
                tokens = self.output(memory) * gate
            elif self.variant == "dual_stream_gated":
                scene_tokens = self._pool(self.scene_queries, self.scene_pool, scene, scene_mask)
                task_tokens = self._pool(self.task_queries, self.task_pool, task, task_mask)
                tokens = self.output(torch.cat([scene_tokens, task_tokens], dim=1)) * gate
            elif self.variant == "robust_relational":
                pooled = self._pool(self.robust_queries, self.robust_pool, memory, full_mask)
                tokens = self.output(pooled) * gate
            elif self.variant == "hierarchical_multiscale":
                scene_summary = self._level_summaries(
                    scene,
                    inputs["oracle_scene_features"][..., 1],
                    scene_mask,
                    self.scene_level_summary,
                )
                task_summary = self._level_summaries(
                    task,
                    inputs["oracle_task_features"][..., 1],
                    task_mask,
                    self.task_level_summary,
                )
                tokens = self.output(
                    torch.cat([memory, scene_summary, task_summary], dim=1)
                ) * gate
            else:
                tokens = self.output(memory) * gate
        return tokens * self.token_mask(inputs).unsqueeze(-1)


def build_oracle_graph_encoder(
    variant: str = "learned_query",
    output_dim: int = 2048,
    hidden_size: int = 512,
    num_graph_tokens: int = 8,
) -> nn.Module:
    if variant == "learned_query":
        return OracleSceneTaskGraphEncoder(
            output_dim=output_dim,
            hidden_size=hidden_size,
            num_graph_tokens=num_graph_tokens,
        )
    if variant in {"typed_nodes", "typed_relational"}:
        return TypedNodeGraphEncoder(
            output_dim=output_dim,
            hidden_size=hidden_size,
            use_relations=variant == "typed_relational",
        )
    if variant in GraphVariationEncoder.VARIANTS:
        return GraphVariationEncoder(
            variant=variant,
            output_dim=output_dim,
            hidden_size=hidden_size,
        )
    raise ValueError(f"Unknown graph input variant: {variant}")


def _encode_graph_tokens_and_mask(
    encoder: nn.Module, inputs: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = encoder(inputs)
    if hasattr(encoder, "token_mask"):
        mask = encoder.token_mask(inputs)
    elif getattr(encoder, "preserves_node_tokens", False):
        mask = torch.cat(
            [inputs["oracle_scene_mask"].bool(), inputs["oracle_task_mask"].bool()], dim=1
        )
    else:
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
    return tokens, mask


def _prepare_graph_inputs(
    encoder: nn.Module,
    inputs: dict[str, torch.Tensor],
    device: torch.device,
    previous: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """Move graph tensors to device and fill filtered temporal history at inference."""
    graph_inputs = {
        key: value.to(device)
        for key, value in inputs.items()
        if key.startswith("oracle_") and isinstance(value, torch.Tensor)
    }
    if getattr(encoder, "variant", None) not in {"temporal_delta", "relative_event"}:
        return graph_inputs, None

    current = {
        key: value
        for key, value in graph_inputs.items()
        if not key.startswith("oracle_prev_")
    }
    required_previous = {
        key.replace("oracle_", "oracle_prev_", 1) for key in current
    }
    if not required_previous.issubset(graph_inputs):
        source = previous if previous is not None else current
        graph_inputs.update({
            key.replace("oracle_", "oracle_prev_", 1): source[key]
            for key in current
        })
    next_previous = {key: value.detach().clone() for key, value in current.items()}
    return graph_inputs, next_previous


class LoRALinear(nn.Module):
    """Minimal full-checkpoint LoRA wrapper for a frozen Linear layer."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout))
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + self.lora_B(self.lora_A(self.dropout(inputs))) * self.scaling


def inject_action_head_lora(action_head: nn.Module, rank: int = 32, alpha: float = 32.0, dropout: float = 0.05) -> list[str]:
    """Inject LoRA into q/k/v projections of GR00T action-head attention blocks."""
    targets = []
    for name, module in list(action_head.named_modules()):
        if not isinstance(module, nn.Linear) or isinstance(module, LoRALinear):
            continue
        if not any(key in name for key in ("q_proj", "k_proj", "v_proj", "to_q", "to_k", "to_v")):
            continue
        parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
        parent = action_head.get_submodule(parent_name) if parent_name else action_head
        setattr(parent, child_name, LoRALinear(module, rank, alpha, dropout))
        targets.append(name)
    if not targets:
        raise RuntimeError("No GR00T action-head attention projections found for LoRA")
    return targets


class ObservationConditionedActionResidual(nn.Module):
    """Bounded graph correction on the flow-matching action velocity."""

    def __init__(self, feature_dim: int = 2048, action_dim: int = 32, hidden_dim: int = 128, max_scale: float = 0.1):
        super().__init__()
        self.max_scale = float(max_scale)
        self.observation_projection = nn.Linear(feature_dim, hidden_dim)
        self.graph_projection = nn.Linear(feature_dim, hidden_dim)
        self.velocity_projection = nn.Linear(action_dim, hidden_dim)
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.correction = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, action_dim))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(values.dtype).unsqueeze(-1)
        return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(self, baseline_velocity: torch.Tensor, observation: torch.Tensor, observation_mask: torch.Tensor, graph_tokens: torch.Tensor, graph_mask: torch.Tensor) -> torch.Tensor:
        obs = torch.tanh(self.observation_projection(self._masked_mean(observation, observation_mask.bool())))
        graph = torch.tanh(self.graph_projection(self._masked_mean(graph_tokens, graph_mask.bool())))
        scale = self.max_scale * torch.sigmoid(self.gate(torch.cat([obs, graph], dim=-1))).unsqueeze(1)
        obs_steps = obs.unsqueeze(1).expand(-1, baseline_velocity.shape[1], -1)
        graph_steps = graph.unsqueeze(1).expand_as(obs_steps)
        velocity = torch.tanh(self.velocity_projection(baseline_velocity))
        correction = torch.tanh(self.correction(torch.cat([obs_steps, graph_steps, velocity], dim=-1)))
        return baseline_velocity + scale * correction


class GraphResidualFusion(nn.Module):
    """Conditionally inject graph information while preserving backbone tokens."""

    def __init__(self, feature_dim: int = 2048, num_heads: int = 8, dropout_probability: float = 0.0):
        super().__init__()
        self.dropout_probability = float(dropout_probability)
        self.residual_scale = 1.0
        self.query_norm = nn.LayerNorm(feature_dim)
        self.graph_norm = nn.LayerNorm(feature_dim)
        self.cross_attention = nn.MultiheadAttention(feature_dim, num_heads, batch_first=True)
        gate_dim = min(128, feature_dim)
        self.visual_summary = nn.Linear(feature_dim, gate_dim, bias=False)
        self.graph_summary = nn.Linear(feature_dim, gate_dim, bias=False)
        self.confidence = nn.Linear(gate_dim * 2, 1)
        nn.init.zeros_(self.cross_attention.out_proj.weight)
        nn.init.zeros_(self.cross_attention.out_proj.bias)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(values.dtype).unsqueeze(-1)
        return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(self, features: torch.Tensor, feature_mask: torch.Tensor, graph_tokens: torch.Tensor, graph_mask: torch.Tensor) -> torch.Tensor:
        normalized_graph = self.graph_norm(graph_tokens)
        residual, _ = self.cross_attention(
            self.query_norm(features), normalized_graph, normalized_graph,
            key_padding_mask=~graph_mask.bool(), need_weights=False,
        )
        feature_summary = self.visual_summary(self._masked_mean(features, feature_mask.bool()))
        graph_summary = self.graph_summary(self._masked_mean(graph_tokens, graph_mask.bool()))
        confidence = torch.sigmoid(
            self.confidence(torch.cat([feature_summary, graph_summary], dim=-1))
        ).unsqueeze(1)
        if self.training and self.dropout_probability > 0:
            keep = (torch.rand(features.shape[0], 1, 1, device=features.device) >= self.dropout_probability).to(features.dtype)
            confidence = confidence * keep
        return features + residual * confidence * self.residual_scale


def _fuse_graph_tokens(backbone_outputs: BatchFeature, graph_tokens: torch.Tensor, graph_mask: torch.Tensor, fusion: nn.Module | None) -> BatchFeature:
    graph_tokens = graph_tokens.to(device=backbone_outputs.backbone_features.device, dtype=backbone_outputs.backbone_features.dtype)
    graph_mask = graph_mask.to(device=backbone_outputs.backbone_attention_mask.device, dtype=backbone_outputs.backbone_attention_mask.dtype)
    if fusion is not None:
        backbone_outputs.backbone_features = fusion(
            backbone_outputs.backbone_features, backbone_outputs.backbone_attention_mask,
            graph_tokens, graph_mask,
        )
        return backbone_outputs
    backbone_outputs.backbone_features = torch.cat([backbone_outputs.backbone_features, graph_tokens], dim=1)
    backbone_outputs.backbone_attention_mask = torch.cat([backbone_outputs.backbone_attention_mask, graph_mask], dim=1)
    return backbone_outputs


class GR00TOracleGraphAdapter(nn.Module):
    """Wrap a GR00T-N1.5 policy and append oracle graph tokens to Eagle tokens."""

    def __init__(self, base_model: nn.Module, graph_encoder: nn.Module | None = None, graph_fusion: nn.Module | None = None):
        super().__init__()
        self.base_model = base_model
        self.graph_encoder = graph_encoder or OracleSceneTaskGraphEncoder()
        self.graph_fusion = graph_fusion
        self.config = base_model.config
        self._previous_oracle_graph_inputs: dict[str, torch.Tensor] | None = None

    def reset_oracle_graph_history(self) -> None:
        self._previous_oracle_graph_inputs = None

    def _augment(self, backbone_outputs: BatchFeature, inputs: dict[str, torch.Tensor]) -> BatchFeature:
        device = backbone_outputs.backbone_features.device
        graph_inputs, previous = _prepare_graph_inputs(
            self.graph_encoder, inputs, device, self._previous_oracle_graph_inputs
        )
        if previous is not None:
            self._previous_oracle_graph_inputs = previous
        graph_tokens, graph_mask = _encode_graph_tokens_and_mask(
            self.graph_encoder, graph_inputs
        )
        return _fuse_graph_tokens(backbone_outputs, graph_tokens, graph_mask, self.graph_fusion)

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
            variant = graph_cfg.get("graph_input_variant", "learned_query")
            self.graph_encoder = build_oracle_graph_encoder(
                variant=variant,
                output_dim=graph_cfg.get("output_dim", 2048),
                hidden_size=graph_cfg.get("hidden_size", 512),
                num_graph_tokens=graph_cfg.get("num_graph_tokens", 8),
            )
            fusion_mode = graph_cfg.get("graph_fusion_mode", "append")
            self.graph_fusion = (
                GraphResidualFusion(
                    feature_dim=graph_cfg.get("output_dim", 2048),
                    dropout_probability=graph_cfg.get("graph_dropout_probability", 0.0),
                )
                if fusion_mode == "residual" else None
            )
            if fusion_mode == "action_residual":
                self.action_head.graph_action_residual = ObservationConditionedActionResidual(
                    feature_dim=graph_cfg.get("output_dim", 2048),
                    action_dim=self.action_head.config.action_dim,
                    max_scale=graph_cfg.get("action_residual_max_scale", 0.1),
                )
            lora_rank = int(graph_cfg.get("lora_rank", 0))
            self.lora_target_modules = (
                inject_action_head_lora(
                    self.action_head, rank=lora_rank,
                    alpha=graph_cfg.get("lora_alpha", lora_rank),
                    dropout=graph_cfg.get("lora_dropout", 0.05),
                ) if lora_rank > 0 else []
            )
            if fusion_mode in {"residual", "action_residual"} and hasattr(self.graph_encoder, "output_gate_enabled"):
                self.graph_encoder.output_gate_enabled = False
            config.oracle_graph_cfg = {
                "graph_input_variant": variant,
                "hidden_size": graph_cfg.get("hidden_size", 512),
                "num_graph_tokens": self.graph_encoder.num_graph_tokens,
                "output_dim": graph_cfg.get("output_dim", 2048),
                "graph_fusion_mode": fusion_mode,
                "graph_dropout_probability": graph_cfg.get("graph_dropout_probability", 0.0),
                "action_residual_max_scale": graph_cfg.get("action_residual_max_scale", 0.1),
                "lora_rank": lora_rank,
                "lora_alpha": graph_cfg.get("lora_alpha", lora_rank),
                "lora_dropout": graph_cfg.get("lora_dropout", 0.05),
                "lora_scope": "action_head_attention",
            }
            self._previous_oracle_graph_inputs: dict[str, torch.Tensor] | None = None

        def reset_oracle_graph_history(self) -> None:
            self._previous_oracle_graph_inputs = None

        def _augment(self, backbone_outputs: BatchFeature, inputs: dict) -> BatchFeature:
            device = backbone_outputs.backbone_features.device
            graph_inputs, previous = _prepare_graph_inputs(
                self.graph_encoder, inputs, device, self._previous_oracle_graph_inputs
            )
            if previous is not None:
                self._previous_oracle_graph_inputs = previous
            graph_tokens, graph_mask = _encode_graph_tokens_and_mask(
                self.graph_encoder, graph_inputs
            )
            if hasattr(self.action_head, "graph_action_residual"):
                backbone_outputs.oracle_graph_tokens = graph_tokens.to(
                    device=device, dtype=backbone_outputs.backbone_features.dtype
                )
                backbone_outputs.oracle_graph_mask = graph_mask.to(
                    device=device, dtype=backbone_outputs.backbone_attention_mask.dtype
                )
                return backbone_outputs
            return _fuse_graph_tokens(backbone_outputs, graph_tokens, graph_mask, self.graph_fusion)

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
