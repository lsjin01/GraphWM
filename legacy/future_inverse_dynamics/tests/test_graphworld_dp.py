import torch

from diffusion_policy.policy.diffusion_transformer_hybrid_image_policy import (
    TaskGraphConditioner,
)
from fid.cli import main


def test_graphworld_task_scene_forward_and_backward() -> None:
    batch, time, task_nodes, scene_nodes = 2, 2, 5, 3
    model = TaskGraphConditioner(
        obs_dim=32, graph_dim=16, hidden_dim=16, max_nodes=8,
        n_head=4, scene_node_dim=12, max_scene_nodes=3,
    )
    obs = torch.randn(batch, time, 32, requires_grad=True)
    task = torch.randn(batch, task_nodes, 16)
    task_mask = torch.ones(batch, task_nodes, dtype=torch.bool)
    task_adj = torch.eye(task_nodes).repeat(batch, 1, 1)
    task_adj[:, :-1, 1:] += torch.eye(task_nodes - 1)
    scene = torch.randn(batch, time, scene_nodes, 12)
    scene_adj = torch.eye(scene_nodes).repeat(batch, time, 1, 1)
    valid = torch.tensor([[1.0, 1.0], [0.0, 0.0]])

    conditioned, future_loss = model(
        obs, task, task_mask, task_adj, scene, scene_adj,
        torch.randn_like(scene), scene_adj, valid, return_aux=True,
    )
    (conditioned.mean() + future_loss).backward()

    assert conditioned.shape == obs.shape
    assert torch.isfinite(future_loss)
    assert obs.grad is not None and torch.isfinite(obs.grad).all()


def test_project_validator() -> None:
    assert main(["validate"]) == 0
