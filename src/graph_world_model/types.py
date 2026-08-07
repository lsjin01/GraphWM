from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GraphBatch:
    """Dense, padded scene-task graphs with persistent node identities."""

    node_features: torch.Tensor
    edge_features: torch.Tensor
    adjacency: torch.Tensor
    node_types: torch.Tensor
    node_mask: torch.Tensor

    def validate(self) -> None:
        batch, nodes, _ = self.node_features.shape
        if self.edge_features.shape[:3] != (batch, nodes, nodes):
            raise ValueError("edge_features must have shape [B, N, N, E]")
        if self.adjacency.shape != (batch, nodes, nodes):
            raise ValueError("adjacency must have shape [B, N, N]")
        if self.node_types.shape != (batch, nodes):
            raise ValueError("node_types must have shape [B, N]")
        if self.node_mask.shape != (batch, nodes):
            raise ValueError("node_mask must have shape [B, N]")

    def to(self, device: str | torch.device) -> GraphBatch:
        return GraphBatch(**{
            name: value.to(device)
            for name, value in vars(self).items()
        })


def stack_graphs(graphs: list[GraphBatch]) -> GraphBatch:
    if not graphs:
        raise ValueError("cannot stack an empty graph list")
    return GraphBatch(**{
        name: torch.cat([getattr(graph, name) for graph in graphs], dim=0)
        for name in vars(graphs[0])
    })

