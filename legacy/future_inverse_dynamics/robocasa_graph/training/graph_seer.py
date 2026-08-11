"""Train the current GraphSeer goal-token architecture.

The world model adds subgoal heads — image features at the END of the current step,
       and normalized time-to-boundary (progress signal).
The action policy cross-attends conditioning TOKENS instead of concatenating them:
       [future img (1s), subgoal img (step end), goal-step text emb (soft over
        pointer), next-step text emb].  Variants: "goalattn" (no subgoal token),
       "goalattn+sub" (all tokens).

Usage: python -m robocasa_graph.training.graph_seer wm | act <variant> | eval
"""
import json
import os
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robocasa_graph.data.sequence_dataset import (
    EpisodeDataset as EpisodeSet, collate_episodes as collate,
    load_episode as load_ep, experiment_splits as splits,
    STEP_EMBEDDINGS as STEP_EMB, MAX_STEPS as MAX_S,
    FUTURE_HORIZON as H, ACTION_HORIZON as CH, IMAGE_DIM as D_IMG, DEVICE,
)
from robocasa_graph.settings import CHECKPOINT_DIR, METRICS_DIR

CKPT = str(CHECKPOINT_DIR)


def boundary_targets(step, img):
    """For each t: index of last frame of current step-run; clamp -100 frames."""
    T = len(step)
    end = np.zeros(T, np.int64)
    i = 0
    while i < T:
        j = i
        while j + 1 < T and step[j + 1] == step[i]:
            j += 1
        end[i:j + 1] = j
        i = j + 1
    dt = (end - np.arange(T)) / 20.0  # in 4Hz steps -> normalize by 20 (5 s)
    return img[end], np.clip(dt, 0, 1).astype(np.float32)


def collate2(batch):
    out = collate(batch)
    B, L = out["mask"].shape
    sub_img = torch.zeros(B, L, D_IMG)
    dtb = torch.zeros(B, L)
    for i, b in enumerate(batch):
        si, dt = boundary_targets(b["step"], b["img"])
        t = len(dt)
        sub_img[i, :t] = torch.from_numpy(si)
        dtb[i, :t] = torch.from_numpy(dt)
    out["sub_img"] = sub_img
    out["dtb"] = dtb
    return out


class WorldModel(nn.Module):
    def __init__(self, d_in=D_IMG + 16, d=1024, d_txt=384):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(),
                                 nn.Linear(d, d), nn.GELU())
        self.gru = nn.GRU(d, d, num_layers=3, batch_first=True, dropout=0.1)
        self.step_pos = nn.Parameter(torch.randn(MAX_S, 128) * 0.02)
        self.k_proj = nn.Linear(d_txt + 128, d)
        self.q_cur = nn.Linear(d, d)
        self.q_fut = nn.Linear(d, d)
        self.fut_img = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, D_IMG))
        self.sub_img = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, D_IMG))
        self.dtb_head = nn.Linear(d, 1)
        self.hold_head = nn.Linear(d, 1)

    def forward(self, x, emb, emb_mask):
        h, _ = self.gru(self.inp(x))
        B, S, _ = emb.shape
        k = self.k_proj(torch.cat([emb, self.step_pos[None, :S].expand(B, -1, -1)], -1))
        def point(q):
            att = torch.einsum("bld,bsd->bls", q, k) / (k.shape[-1] ** 0.5)
            return att.masked_fill(~emb_mask[:, None, :], -1e9)
        return dict(h=h, att_c=point(self.q_cur(h)), att_f=point(self.q_fut(h)),
                    fimg=self.fut_img(h), simg=self.sub_img(h),
                    dtb=self.dtb_head(h).squeeze(-1), hold=self.hold_head(h).squeeze(-1))


def shift(t, n):
    """Shift a padded sequence; callers must apply ``future_mask`` to its tail."""
    padding = torch.zeros_like(t[:, :n])
    return torch.cat([t[:, n:], padding], 1)


def future_mask(mask, n):
    """Positions whose current and t+n frames are both real episode frames."""
    padding = torch.zeros_like(mask[:, :n])
    return mask & torch.cat([mask[:, n:], padding], 1)


def wm2_losses(o, b):
    m = b["mask"].float()
    fm = future_mask(b["mask"], H)
    future_step = shift(b["step"], H).masked_fill(~fm, -100)
    L = {}
    L["step_c"] = F.cross_entropy(o["att_c"].flatten(0, 1), b["step"].flatten(), ignore_index=-100)
    L["step_f"] = F.cross_entropy(o["att_f"].flatten(0, 1), future_step.flatten(), ignore_index=-100)
    future_weight = fm.float()
    L["img_f"] = (((o["fimg"] - shift(b["img"], H)) ** 2 * future_weight[..., None]).sum()
                    / future_weight.sum().clamp_min(1) / D_IMG * 50)
    L["img_s"] = ((o["simg"] - b["sub_img"]) ** 2 * m[..., None]).sum() / m.sum() / D_IMG * 50
    L["dtb"] = (F.smooth_l1_loss(o["dtb"], b["dtb"], reduction="none") * m).sum() / m.sum() * 5
    L["hold"] = (F.binary_cross_entropy_with_logits(o["hold"], b["hold"], reduction="none") * m).sum() / m.sum()
    return sum(L.values()), L


class ActionPolicy(nn.Module):
    def __init__(self, variant, d=1024, d_txt=384, a_dim=12, n_tok=4):
        super().__init__()
        self.variant = variant
        self.obs_proj = nn.Sequential(nn.LayerNorm(D_IMG + 16), nn.Linear(D_IMG + 16, d), nn.GELU())
        self.tok_img = nn.Linear(D_IMG, d)
        self.tok_sub = nn.Linear(D_IMG, d)
        self.tok_goal = nn.Linear(d_txt, d)
        self.tok_next = nn.Linear(d_txt, d)
        self.tok_type = nn.Parameter(torch.randn(n_tok, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, CH * a_dim))
        self.a_dim = a_dim

    def forward(self, x, fimg, simg, goal, nxt):
        B, L, _ = x.shape
        q = self.obs_proj(x)                                   # [B,L,d]
        toks = [self.tok_img(fimg) + self.tok_type[0],
                self.tok_goal(goal) + self.tok_type[2],
                self.tok_next(nxt) + self.tok_type[3]]
        if "sub" in self.variant:
            toks.insert(1, self.tok_sub(simg) + self.tok_type[1])
        kv = torch.stack(toks, 2)                              # [B,L,K,d]
        qf = q.reshape(B * L, 1, -1)
        kvf = kv.reshape(B * L, kv.shape[2], -1)
        fused, _ = self.attn(qf, kvf, kvf)
        fused = fused.reshape(B, L, -1)
        o = self.out(torch.cat([q, fused], -1))
        return o.view(B, L, CH, self.a_dim)


def goal_tokens(o, emb):
    """Soft-selected step text embeddings for current and +1s pointer."""
    p_c = o["att_c"].softmax(-1)                                # [B,L,S]
    p_f = o["att_f"].softmax(-1)
    goal = torch.einsum("bls,bsd->bld", p_c, emb)
    nxt = torch.einsum("bls,bsd->bld", p_f, emb)
    return goal, nxt


def train_wm():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tr, va, _, _ = splits()
    dl = torch.utils.data.DataLoader(EpisodeSet(tr), batch_size=24, shuffle=True,
                                     collate_fn=collate2, num_workers=12)
    wm = WorldModel().to(DEVICE)
    print("world model params:", round(sum(p.numel() for p in wm.parameters()) / 1e6, 1), "M")
    opt = torch.optim.AdamW(wm.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    for epoch in range(20):
        wm.train(); tot = 0
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            loss, _ = wm2_losses(wm(b["x"], b["emb"], b["emb_mask"]), b)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            opt.step(); tot += loss.item()
        sched.step()
        print(f"world model epoch {epoch:02d} loss {tot/len(dl):.4f}", flush=True)
        torch.save(wm.state_dict(), os.path.join(CKPT, "graphseer2_wm.pt"))


def train_act(variant):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    wm = WorldModel().to(DEVICE)
    wm.load_state_dict(torch.load(os.path.join(CKPT, "graphseer2_wm.pt"), weights_only=True))
    wm.eval()
    tr, _, _, _ = splits()
    dl = torch.utils.data.DataLoader(EpisodeSet(tr), batch_size=24, shuffle=True,
                                     collate_fn=collate2, num_workers=12)
    net = ActionPolicy(variant).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
    for epoch in range(15):
        net.train(); tot = 0
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.no_grad():
                o = wm(b["x"], b["emb"], b["emb_mask"])
                goal, nxt = goal_tokens(o, b["emb"])
            pred = net(b["x"], o["fimg"], o["simg"], goal, nxt)
            m = b["mask"][..., None, None].float()
            loss = (F.smooth_l1_loss(pred, b["chunks"], reduction="none") * m).sum() / m.sum()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); tot += loss.item()
        sched.step()
        print(f"action[{variant}] epoch {epoch:02d} loss {tot/len(dl):.5f}", flush=True)
        torch.save(net.state_dict(), os.path.join(CKPT, f"graphseer2_act_{variant}.pt"))


@torch.no_grad()
def evaluate():
    wm = WorldModel().to(DEVICE)
    wm.load_state_dict(torch.load(os.path.join(CKPT, "graphseer2_wm.pt"), weights_only=True))
    wm.eval()
    nets = {}
    for v in ("goalattn", "goalattn+sub"):
        p = os.path.join(CKPT, f"graphseer2_act_{v}.pt")
        if os.path.exists(p):
            nets[v] = ActionPolicy(v).to(DEVICE)
            nets[v].load_state_dict(torch.load(p, weights_only=True))
            nets[v].eval()
    _, _, seen_test, unseen = splits()
    res = {}
    for split, items in (("seen_test", seen_test), ("unseen", unseen)):
        agg = dict(n=0, l1={v: 0.0 for v in nets}, bl1={v: [0.0, 0] for v in nets},
                   dtb_mae=0.0)
        for task, ep in items:
            d = load_ep(task, ep)
            emb = torch.from_numpy(STEP_EMB[task][:MAX_S])[None].to(DEVICE)
            em = torch.ones(1, emb.shape[1], dtype=torch.bool, device=DEVICE)
            x = torch.from_numpy(d["x"])[None].to(DEVICE)
            o = wm(x, emb, em)
            goal, nxt = goal_tokens(o, emb)
            gt = torch.from_numpy(d["chunks"])[None].to(DEVICE)
            _, dtb_t = boundary_targets(d["step"], d["img"])
            agg["dtb_mae"] += float(np.abs(o["dtb"][0].cpu().numpy() - dtb_t).mean()) * 5.0
            st = d["step"]; T = len(st)
            bmask = np.zeros(T, bool)
            for c in np.flatnonzero(np.diff(st) != 0) + 1:
                bmask[max(0, c - 2):c + 3] = True
            bm = torch.from_numpy(bmask).to(DEVICE)
            for v, net in nets.items():
                pred = net(x, o["fimg"], o["simg"], goal, nxt)
                l1 = F.l1_loss(pred, gt, reduction="none").mean((-1, -2))[0]
                agg["l1"][v] += l1.mean().item()
                agg["bl1"][v][0] += l1[bm].sum().item()
                agg["bl1"][v][1] += int(bm.sum())
            agg["n"] += 1
        res[split] = dict(
            action_l1={v: round(l / agg["n"], 5) for v, l in agg["l1"].items()},
            boundary_l1={v: round(s / max(n, 1), 5) for v, (s, n) in agg["bl1"].items()},
            time_to_boundary_mae_s=round(agg["dtb_mae"] / agg["n"], 3))
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "graph_seer_metrics.json", "w") as handle:
        json.dump(res, handle, indent=1)
    print(json.dumps(res, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("wm", "act", "eval"))
    parser.add_argument("variant", nargs="?", choices=("goalattn", "goalattn+sub"))
    args = parser.parse_args()
    if args.command == "wm":
        train_wm()
    elif args.command == "act":
        if args.variant is None:
            parser.error("act requires a variant")
        train_act(args.variant)
    else:
        evaluate()


if __name__ == "__main__":
    main()
