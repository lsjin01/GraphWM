"""Single-task BC policy (BCPolicyNet) — upper-bound check for one task."""
import os
import sys

import numpy as np
import torch

from ..policy_api import ChunkedPolicy, EpisodeMeta, EvalObs
from ..conventions import CAMERAS


class BCSinglePolicy(ChunkedPolicy):
    def __init__(self, ckpt="ckpt/bc_single_preparecoffee.pt", repo_root=None,
                 device="cuda", replan_every=5):
        super().__init__(replan_every=replan_every)
        self.device = device
        root = repo_root or os.environ.get("RC365_REPO")
        from robocasa_graph.training.behavior_cloning import BCPolicyNet
        self.net = BCPolicyNet().to(device).eval()
        self.net.load_state_dict(torch.load(os.path.join(root, ckpt), weights_only=True))
        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def reset(self, meta: EpisodeMeta):
        super().reset(meta)
        self.buf = []

    @torch.no_grad()
    def _encode(self, images):
        x = np.stack([images[c] for c in CAMERAS])
        x = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, 224, mode="bilinear", align_corners=False)
        x = (x - self._mean) / self._std
        with torch.autocast("cuda", torch.bfloat16):
            f = self.dino(x).float()
        return f.reshape(-1).cpu().numpy()

    @torch.no_grad()
    def plan(self, obs: EvalObs) -> np.ndarray:
        feat = self._encode(obs.images)
        self.buf.append(np.concatenate([feat, obs.state.astype(np.float32)]))
        x = torch.from_numpy(np.stack(self.buf))[None].to(self.device)
        pred = self.net(x)                      # [1,L,CH,12]
        return pred[0, -1].cpu().numpy()
