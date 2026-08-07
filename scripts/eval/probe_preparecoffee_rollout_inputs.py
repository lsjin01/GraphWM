#!/usr/bin/env python3
"""Run one real RoboCasa reset and report the first policy input."""

from __future__ import annotations

import argparse

import hydra
import torch
from omegaconf import OmegaConf


class StopAfterFirstPolicyCall(RuntimeError):
    pass


class ProbePolicy(torch.nn.Module):
    def __init__(self, action_dim: int, action_steps: int):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.action_dim = action_dim
        self.action_steps = action_steps

    @property
    def device(self):
        return self.anchor.device

    @property
    def dtype(self):
        return self.anchor.dtype

    def reset(self):
        pass

    def predict_action(self, obs_dict):
        print("PROBE_POLICY_KEYS=" + ",".join(sorted(obs_dict.keys())), flush=True)
        print("PROBE_POLICY_HAS_GRAPH=" + str("graph" in obs_dict), flush=True)
        raise StopAfterFirstPolicyCall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--output-dir", default="/tmp/preparecoffee_runner_probe")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.task.env_runner.n_train = 0
    cfg.task.env_runner.n_test = 1
    cfg.task.env_runner.n_envs = 1
    cfg.task.env_runner.n_test_vis = 0
    cfg.task.env_runner.env_kwargs.env_name = "PrepareCoffee"
    cfg.task.env_runner.env_kwargs.split = None
    runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=args.output_dir)
    policy = ProbePolicy(
        action_dim=int(cfg.shape_meta.action.shape[0]),
        action_steps=int(cfg.n_action_steps),
    ).cuda()
    try:
        runner.run(policy)
    except StopAfterFirstPolicyCall:
        print("PROBE_STOPPED_AFTER_FIRST_POLICY_CALL=true", flush=True)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
