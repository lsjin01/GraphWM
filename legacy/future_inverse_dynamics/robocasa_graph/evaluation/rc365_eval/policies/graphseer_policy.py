"""GraphSeer v1 policy: online DINOv2 -> plan-conditioned WM2 -> goal-token
action chunks, executed receding-horizon.

Requires (paths relative to the repo root, override via constructor):
  ckpt/graphseer2_wm.pt, ckpt/graphseer2_act_<variant>.pt
  step_labels/<task>/step_emb.npy   (plan embeddings; new tasks: run the LLM
      decomposition + embed_steps.py first)
"""
import os
import sys

import numpy as np
import torch

from ..policy_api import ChunkedPolicy, EpisodeMeta, EvalObs
from ..conventions import CAMERAS

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "robocasa365")) if os.path.isdir(os.path.join(REPO, "robocasa365")) else sys.path.insert(0, REPO)


class GraphSeerPolicy(ChunkedPolicy):
    def __init__(self, variant="goalattn+sub", repo_root=None, device="cuda",
                 replan_every=5, feat_stride=5):
        super().__init__(replan_every=replan_every)
        self.device = device
        self.feat_stride = feat_stride
        root = repo_root or os.environ.get("RC365_REPO",
                                           os.path.dirname(os.path.dirname(os.path.dirname(
                                               os.path.dirname(os.path.abspath(__file__))))))
        sys.path.insert(0, root)
        from train_graphseer2 import WorldModel2, ActionNetV2, goal_tokens
        from train_graphseer import MAX_S
        self.MAX_S = MAX_S
        self.goal_tokens = goal_tokens
        self.root = root

        self.wm = WorldModel2().to(device).eval()
        self.wm.load_state_dict(torch.load(os.path.join(root, "ckpt/graphseer2_wm.pt"),
                                           weights_only=True))
        self.act_net = ActionNetV2(variant).to(device).eval()
        self.act_net.load_state_dict(torch.load(
            os.path.join(root, f"ckpt/graphseer2_act_{variant}.pt"), weights_only=True))

        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def reset(self, meta: EpisodeMeta):
        super().reset(meta)
        emb_path = os.path.join(self.root, "step_labels", meta.task, "step_emb.npy")
        if not os.path.exists(emb_path):
            raise FileNotFoundError(
                f"no plan embeddings for task '{meta.task}' — create task_priors.json "
                f"entry and run make_step_labels.py + embed_steps.py")
        emb = np.load(emb_path)[:self.MAX_S]
        self.emb = torch.from_numpy(emb)[None].to(self.device)
        self.emb_mask = torch.ones(1, self.emb.shape[1], dtype=torch.bool, device=self.device)
        self.buf = []          # 4 Hz inputs: [D_IMG+16]
        self._last_chunk = None

    @torch.no_grad()
    def _encode(self, images):
        x = np.stack([images[c] for c in CAMERAS])          # [3,H,W,3]
        x = torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, 224, mode="bilinear", align_corners=False)
        x = (x - self._mean) / self._std
        with torch.autocast("cuda", torch.bfloat16):
            f = self.dino(x).float()                        # [3,384]
        return f.reshape(-1).cpu().numpy()

    @torch.no_grad()
    def plan(self, obs: EvalObs) -> np.ndarray:
        feat = self._encode(obs.images)
        self.buf.append(np.concatenate([feat, obs.state.astype(np.float32)]))
        x = torch.from_numpy(np.stack(self.buf))[None].to(self.device)
        o = self.wm(x, self.emb, self.emb_mask)
        goal, nxt = self.goal_tokens(o, self.emb)
        pred = self.act_net(x, o["fimg"], o["simg"], goal, nxt)   # [1,L,CH,12]
        return pred[0, -1].cpu().numpy()                          # latest chunk
