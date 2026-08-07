"""Dataset-independent observation-conditioned graph world model.

The model deliberately consumes continuous observation and instruction tokens
rather than simulator task ids or VLA-internal features.  Dataset adapters are
responsible for producing a canonical GraphBatch and encoder tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from graph_world_model.model import GraphWorldModelOutput
from graph_world_model.types import GraphBatch


@dataclass
class IndependentWorldModelInput:
    """Portable WM contract.

    observation_tokens: visual/proprioceptive tokens [B, O, Do].
    instruction_tokens: language tokens [B, L, Di].
    Masks use True for valid tokens.  The graph uses canonical semantic node
    features and must not encode a dataset-local node index or task id.
    """

    observation_tokens: torch.Tensor
    instruction_tokens: torch.Tensor
    scene_graph: GraphBatch
    task_graph: GraphBatch
    # [B, Ns, Nt], True when a scene entity grounds a task node.
    task_scene_grounding: torch.Tensor
    observation_mask: torch.Tensor | None = None
    instruction_mask: torch.Tensor | None = None
    # 0/1/2 correspond to one, two, and four meaningful graph transitions.
    prediction_horizon: torch.Tensor | None = None

    def validate(self) -> None:
        self.scene_graph.validate()
        self.task_graph.validate()
        batch, scene_nodes, _ = self.scene_graph.node_features.shape
        task_batch, task_nodes, _ = self.task_graph.node_features.shape
        if task_batch != batch:
            raise ValueError("scene_graph and task_graph batch sizes must match")
        if self.task_scene_grounding.shape != (batch, scene_nodes, task_nodes):
            raise ValueError("task_scene_grounding must have shape [B, Ns, Nt]")
        if self.observation_tokens.ndim != 3 or self.observation_tokens.shape[0] != batch:
            raise ValueError("observation_tokens must have shape [B, O, Do]")
        if self.instruction_tokens.ndim != 3 or self.instruction_tokens.shape[0] != batch:
            raise ValueError("instruction_tokens must have shape [B, L, Di]")
        for name, mask, tokens in (
            ("observation_mask", self.observation_mask, self.observation_tokens),
            ("instruction_mask", self.instruction_mask, self.instruction_tokens),
        ):
            if mask is not None and mask.shape != tokens.shape[:2]:
                raise ValueError(f"{name} must match the first two token dimensions")


@dataclass
class SceneTaskGraphWorldModelOutput:
    """Joint prediction of scene, task, and cross-graph relations."""

    scene: GraphWorldModelOutput
    task: GraphWorldModelOutput
    grounding_logits: torch.Tensor


class IndependentObservationGraphWorldModel(nn.Module):
    """Predict a graph waypoint from observation, graph, and instruction.

    This module has no VLA, dataset, task-index, or fixed-node-order dependency.
    Both the hierarchical scene graph and hierarchical task graph are encoded;
    explicit grounding edges connect their nodes.
    It predicts node feature deltas and the next/goal adjacency over persistent
    input entities.  Node birth/death can be added later with slot decoding;
    the present contract assumes tracked identities within a transition.
    """

    def __init__(
        self,
        node_dim: int = 32,
        edge_dim: int = 6,
        task_node_dim: int = 32,
        task_edge_dim: int = 6,
        observation_dim: int = 512,
        instruction_dim: int = 768,
        hidden_dim: int = 256,
        num_node_types: int = 5,
        num_task_node_types: int = 5,
        num_heads: int = 8,
        fusion_layers: int = 4,
        message_passing_steps: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.task_node_encoder = nn.Linear(task_node_dim, hidden_dim)
        self.task_edge_encoder = nn.Linear(task_edge_dim, hidden_dim)
        self.observation_encoder = nn.Linear(observation_dim, hidden_dim)
        self.instruction_encoder = nn.Linear(instruction_dim, hidden_dim)
        self.type_embedding = nn.Embedding(num_node_types, hidden_dim)
        self.task_type_embedding = nn.Embedding(num_task_node_types, hidden_dim)
        self.horizon_embedding = nn.Embedding(3, hidden_dim)
        # scene, task, observation, instruction
        self.modality_embedding = nn.Parameter(torch.empty(4, hidden_dim))
        nn.init.normal_(self.modality_embedding, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(layer, fusion_layers)
        self.message_passing_steps = message_passing_steps
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.GRUCell(hidden_dim, hidden_dim)
        self.node_delta_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, node_dim),
        )
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1),
        )
        self.affected_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))
        self.task_node_delta_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, task_node_dim),
        )
        self.task_edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1),
        )
        self.task_affected_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1)
        )
        self.grounding_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, inputs: IndependentWorldModelInput) -> SceneTaskGraphWorldModelOutput:
        inputs.validate()
        graph = inputs.scene_graph
        task_graph = inputs.task_graph
        batch, nodes, _ = graph.node_features.shape
        task_nodes = task_graph.node_features.shape[1]

        node_state = (
            self.node_encoder(graph.node_features)
            + self.type_embedding(graph.node_types)
            + self.modality_embedding[0]
        )
        task_state = (
            self.task_node_encoder(task_graph.node_features)
            + self.task_type_embedding(task_graph.node_types)
            + self.modality_embedding[1]
        )
        observation = self.observation_encoder(inputs.observation_tokens) + self.modality_embedding[2]
        instruction = self.instruction_encoder(inputs.instruction_tokens) + self.modality_embedding[3]
        tokens = torch.cat((node_state, task_state, observation, instruction), dim=1)

        obs_mask = inputs.observation_mask
        if obs_mask is None:
            obs_mask = torch.ones(observation.shape[:2], dtype=torch.bool, device=tokens.device)
        instruction_mask = inputs.instruction_mask
        if instruction_mask is None:
            instruction_mask = torch.ones(instruction.shape[:2], dtype=torch.bool, device=tokens.device)
        valid = torch.cat((graph.node_mask, task_graph.node_mask, obs_mask, instruction_mask), dim=1)
        tokens = self.fusion(tokens, src_key_padding_mask=~valid)
        state = tokens[:, :nodes]
        task_state = tokens[:, nodes:nodes + task_nodes]
        horizon = inputs.prediction_horizon
        if horizon is None:
            horizon = torch.zeros(batch, dtype=torch.long, device=state.device)
        if horizon.shape != (batch,):
            raise ValueError("prediction_horizon must have shape [B]")
        horizon_state = self.horizon_embedding(horizon)
        state = state + horizon_state[:, None, :]
        task_state = task_state + horizon_state[:, None, :]

        # Exchange information specifically along task-scene grounding edges.
        grounding = (
            inputs.task_scene_grounding.bool()
            & graph.node_mask[:, :, None]
            & task_graph.node_mask[:, None, :]
        )
        grounded_task = torch.einsum("bst,bth->bsh", grounding.float(), task_state)
        grounded_task = grounded_task / grounding.sum(-1, keepdim=True).clamp_min(1)
        state = state + grounded_task

        # Preserve hierarchical task structure before grounding it into scene nodes.
        task_edge_state = self.task_edge_encoder(task_graph.edge_features)
        valid_task_edges = (
            task_graph.adjacency
            & task_graph.node_mask[:, :, None]
            & task_graph.node_mask[:, None, :]
        )
        task_sender = task_state[:, :, None, :].expand(-1, -1, task_nodes, -1)
        task_receiver = task_state[:, None, :, :].expand(-1, task_nodes, -1, -1)
        task_messages = self.message(torch.cat((task_sender, task_receiver, task_edge_state), -1))
        task_messages = task_messages * valid_task_edges.unsqueeze(-1)
        task_messages = task_messages.sum(1) / valid_task_edges.sum(1).clamp_min(1).unsqueeze(-1)
        task_state = self.update(
            task_messages.reshape(-1, task_state.shape[-1]),
            task_state.reshape(-1, task_state.shape[-1]),
        ).reshape(batch, task_nodes, -1)
        grounded_task = torch.einsum("bst,bth->bsh", grounding.float(), task_state)
        grounded_task = grounded_task / grounding.sum(-1, keepdim=True).clamp_min(1)
        state = state + grounded_task

        edge_state = self.edge_encoder(graph.edge_features)
        valid_edges = graph.adjacency & graph.node_mask[:, :, None] & graph.node_mask[:, None, :]
        for _ in range(self.message_passing_steps):
            sender = state[:, :, None, :].expand(-1, -1, nodes, -1)
            receiver = state[:, None, :, :].expand(-1, nodes, -1, -1)
            messages = self.message(torch.cat((sender, receiver, edge_state), dim=-1))
            messages = messages * valid_edges.unsqueeze(-1)
            messages = messages.sum(1) / valid_edges.sum(1).clamp_min(1).unsqueeze(-1)
            state = self.update(messages.reshape(-1, state.shape[-1]), state.reshape(-1, state.shape[-1]))
            state = state.reshape(batch, nodes, -1)

        sender = state[:, :, None, :].expand(-1, -1, nodes, -1)
        receiver = state[:, None, :, :].expand(-1, nodes, -1, -1)
        scene_output = GraphWorldModelOutput(
            node_delta=self.node_delta_head(state) * graph.node_mask.unsqueeze(-1),
            edge_logits=self.edge_head(torch.cat((sender, receiver), dim=-1)).squeeze(-1),
            affected_logits=self.affected_head(state).squeeze(-1),
            selected_indices=torch.arange(nodes, device=state.device)[None].expand(batch, -1),
        )
        task_sender = task_state[:, :, None, :].expand(-1, -1, task_nodes, -1)
        task_receiver = task_state[:, None, :, :].expand(-1, task_nodes, -1, -1)
        task_output = GraphWorldModelOutput(
            node_delta=self.task_node_delta_head(task_state) * task_graph.node_mask.unsqueeze(-1),
            edge_logits=self.task_edge_head(
                torch.cat((task_sender, task_receiver), dim=-1)
            ).squeeze(-1),
            affected_logits=self.task_affected_head(task_state).squeeze(-1),
            selected_indices=torch.arange(task_nodes, device=state.device)[None].expand(batch, -1),
        )
        scene_pair = state[:, :, None, :].expand(-1, -1, task_nodes, -1)
        task_pair = task_state[:, None, :, :].expand(-1, nodes, -1, -1)
        grounding_logits = self.grounding_head(
            torch.cat((scene_pair, task_pair), dim=-1)
        ).squeeze(-1)
        return SceneTaskGraphWorldModelOutput(scene_output, task_output, grounding_logits)
