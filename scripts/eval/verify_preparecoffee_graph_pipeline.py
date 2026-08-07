#!/usr/bin/env python3
"""Verify that restored PrepareCoffee checkpoints consume graph inputs end to end."""
import argparse
import copy
import hashlib
import json
import pathlib
import tempfile

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from diffusion_policy.common.pytorch_util import dict_apply


GRAPH_KEYS = (
    "graph_plan", "graph_mask", "graph_adj", "scene_nodes", "scene_adj",
    "future_scene_nodes", "future_scene_adj", "future_scene_valid", "graph_stage",
)


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def batch_to(batch, device):
    return dict_apply(batch, lambda value: value.unsqueeze(0).to(device))


def verify(checkpoint, device, inference_steps):
    payload = torch.load(open(checkpoint, "rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    with tempfile.TemporaryDirectory(prefix="verify_preparecoffee_") as output_dir:
        workspace_cls = hydra.utils.get_class(cfg._target_)
        workspace = workspace_cls(cfg, output_dir=output_dir)
        # No legacy/partial loading is permitted in this verification.
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(device).eval()
    policy.num_inference_steps = inference_steps

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    sample = batch_to(dataset.datasets[0][0], device)
    obs = sample["obs"]
    missing = [key for key in GRAPH_KEYS if key not in obs]
    if missing:
        raise RuntimeError(f"Graph inputs missing from actual dataset sample: {missing}")

    calls = {"count": 0}
    handle = policy.graph_conditioner.register_forward_hook(
        lambda *_: calls.__setitem__("count", calls["count"] + 1))
    with torch.inference_mode():
        torch.manual_seed(12345)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(12345)
        normal_action = policy.predict_action(obs)["action"]
        normal_calls = calls["count"]

        altered = {key: value.clone() for key, value in obs.items()}
        altered["graph_plan"].zero_()
        altered["graph_adj"].zero_()
        altered["scene_nodes"].zero_()
        altered["scene_adj"].zero_()
        calls["count"] = 0
        torch.manual_seed(12345)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(12345)
        altered_action = policy.predict_action(altered)["action"]
        altered_calls = calls["count"]
    handle.remove()

    delta = (normal_action - altered_action).float()
    graph_state_keys = [
        key for key in payload["state_dicts"]["model"]
        if "graph_conditioner" in key
    ]
    return {
        "checkpoint": str(checkpoint),
        "policy_target": str(cfg.policy._target_),
        "strict_checkpoint_load": True,
        "graph_enabled": bool(cfg.policy.graph_conditioning.enabled),
        "graph_conditioner_state_keys": len(graph_state_keys),
        "input_shapes": {key: list(obs[key].shape) for key in GRAPH_KEYS},
        "input_sha256": {key: digest(obs[key]) for key in GRAPH_KEYS},
        "normal_conditioner_calls": normal_calls,
        "altered_conditioner_calls": altered_calls,
        "fixed_noise_action_linf_delta": float(delta.abs().max()),
        "fixed_noise_action_l2_delta": float(torch.linalg.vector_norm(delta)),
        "graph_changes_action": bool(delta.abs().max() > 1e-7),
        "diagnostic_inference_steps": inference_steps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=pathlib.Path, required=True)
    parser.add_argument("--future", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--inference-steps", type=int, default=10)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    result = {
        "format": "preparecoffee_graph_pipeline_verification.v1",
        "current": verify(args.current, args.device, args.inference_steps),
        "future": verify(args.future, args.device, args.inference_steps),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
