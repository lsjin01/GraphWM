from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from graph_world_model.types import GraphBatch


@dataclass
class SelectedSubgraph:
    node_features: torch.Tensor
    edge_features: torch.Tensor
    adjacency: torch.Tensor
    node_types: torch.Tensor
    node_mask: torch.Tensor
    original_indices: torch.Tensor
    affected_logits: torch.Tensor


class ActionAffectedSubgraphSelector(nn.Module):
    """Select high-recall action context while retaining full-graph indices."""

    def __init__(
        self,
        node_dim: int,
        action_dim: int,
        hidden_dim: int,
        context_topk: int,
        propagation_steps: int = 2,
    ) -> None:
        super().__init__()
        self.context_topk = context_topk
        self.propagation_steps = propagation_steps
        self.node_projection = nn.Linear(node_dim, hidden_dim)
        self.action_projection = nn.Linear(action_dim, hidden_dim)
        self.score = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, graph: GraphBatch, action: torch.Tensor) -> SelectedSubgraph:
        graph.validate()
        node_state = self.node_projection(graph.node_features)
        action_state = self.action_projection(action).unsqueeze(1).expand_as(node_state)
        local = node_state
        adjacency = graph.adjacency.float()
        adjacency = adjacency + torch.eye(
            adjacency.shape[-1], device=adjacency.device
        ).unsqueeze(0)
        adjacency = adjacency * graph.node_mask[:, None, :] * graph.node_mask[:, :, None]
        adjacency = adjacency / adjacency.sum(-1, keepdim=True).clamp_min(1.0)
        context = local
        for _ in range(self.propagation_steps):
            context = adjacency @ context
        affected_logits = self.score(
            torch.cat([local, context, action_state], dim=-1)
        ).squeeze(-1)
        affected_logits = affected_logits.masked_fill(~graph.node_mask, -torch.inf)

        topk = min(self.context_topk, graph.node_features.shape[1])
        indices = affected_logits.topk(topk, dim=1).indices
        indices = indices.sort(dim=1).values
        node_gather = indices.unsqueeze(-1).expand(-1, -1, graph.node_features.shape[-1])
        nodes = graph.node_features.gather(1, node_gather)
        types = graph.node_types.gather(1, indices)
        mask = graph.node_mask.gather(1, indices)

        batch = torch.arange(indices.shape[0], device=indices.device)[:, None, None]
        rows = indices[:, :, None].expand(-1, -1, topk)
        cols = indices[:, None, :].expand(-1, topk, -1)
        sub_adjacency = graph.adjacency[batch, rows, cols]
        sub_edges = graph.edge_features[batch, rows, cols]
        return SelectedSubgraph(
            node_features=nodes,
            edge_features=sub_edges,
            adjacency=sub_adjacency,
            node_types=types,
            node_mask=mask,
            original_indices=indices,
            affected_logits=affected_logits,
        )

