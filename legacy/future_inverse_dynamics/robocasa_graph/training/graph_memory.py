"""GraphMem v2 (plan-conditioned): LLM task-graph steps condition perception.

The model receives the flattened plan (frozen text embeddings of steps) and
points, at every timestep, to the currently-active step via cross-attention —
so recognition is bound to the plan's entities and transfers to UNSEEN tasks
whose plans are new token sets in the same embedding space.

Heads: step pointer (CE over the task's steps), aux: holding, moving,
near-class, stage.

Usage: python -m robocasa_graph.training.graph_memory train | eval
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robocasa_graph.settings import CHECKPOINT_DIR, FEATURE_DIR, LABEL_DIR, METRICS_DIR, STEP_LABEL_DIR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT, GT, SL = map(str, (FEATURE_DIR, LABEL_DIR, STEP_LABEL_DIR))
CKPT = str(CHECKPOINT_DIR)
STAGES = json.load(open(os.path.join(GT, "stage_vocab.json")))
NEAR_CLASSES = ["none", "Counter", "Cabinet", "Fridge", "Stove", "Sink", "Microwave",
                "CoffeeMachine", "Dishwasher", "Oven", "Toaster", "Blender", "other"]
DEVICE = "cuda"
UNSEEN_TASKS = ["ArrangeTea", "LoadDishwasher", "SearingMeat",
                "MakeIceLemonade", "GatherTableware", "WaffleReheat"]
ALL_TASKS = sorted(os.listdir(FEAT))
SEEN_TASKS = [t for t in ALL_TASKS if t not in UNSEEN_TASKS]
MAX_S = 24

STEP_EMB = {t: np.load(os.path.join(SL, t, "step_emb.npy")) for t in ALL_TASKS}
STEP_META = {t: json.load(open(os.path.join(SL, t, "steps.json"))) for t in ALL_TASKS}


def eps_of(task):
    return [ep for ep in range(100)
            if os.path.exists(os.path.join(FEAT, task, f"episode_{ep:06d}.npz"))
            and os.path.exists(os.path.join(SL, task, f"episode_{ep:06d}.npz"))]


def load_ep(task, ep):
    f = np.load(os.path.join(FEAT, task, f"episode_{ep:06d}.npz"))
    g = np.load(os.path.join(GT, task, f"episode_{ep:06d}.npz"))
    s = np.load(os.path.join(SL, task, f"episode_{ep:06d}.npz"))
    idx = f["idx"]
    idx = idx[idx < len(g["stage"])]
    n = len(idx)
    x = np.concatenate([f["feat"][:n].reshape(n, -1), g["proprio"][idx]], 1)
    return (x.astype(np.float32), s["step"][idx], g["holding"][idx].astype(np.float32),
            g["moving"][idx].astype(np.float32), g["near"][idx], g["stage"][idx])


class EpisodeSet(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        task, ep = self.items[i]
        return (*load_ep(task, ep), STEP_EMB[task])


def collate(batch):
    L = max(len(b[0]) for b in batch)
    B, D = len(batch), batch[0][0].shape[1]
    x = torch.zeros(B, L, D)
    step = torch.full((B, L), -100, dtype=torch.long)
    hold = torch.zeros(B, L); mov = torch.zeros(B, L)
    near = torch.full((B, L), -100, dtype=torch.long)
    stage = torch.full((B, L), -100, dtype=torch.long)
    mask = torch.zeros(B, L, dtype=torch.bool)
    emb = torch.zeros(B, MAX_S, 384)
    emb_mask = torch.zeros(B, MAX_S, dtype=torch.bool)
    for i, (xi, si, hi, mi, ni, gi, ei) in enumerate(batch):
        t = len(xi)
        x[i, :t] = torch.from_numpy(xi)
        step[i, :t] = torch.from_numpy(si)
        hold[i, :t] = torch.from_numpy(hi); mov[i, :t] = torch.from_numpy(mi)
        near[i, :t] = torch.from_numpy(ni); stage[i, :t] = torch.from_numpy(gi)
        mask[i, :t] = True
        S = min(len(ei), MAX_S)
        emb[i, :S] = torch.from_numpy(ei[:S])
        emb_mask[i, :S] = True
    return x, step, hold, mov, near, stage, mask, emb, emb_mask


class PlanCondNet(nn.Module):
    def __init__(self, d_in=3 * 384 + 16, d=1024, d_txt=384):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(),
                                 nn.Linear(d, d), nn.GELU())
        self.gru = nn.GRU(d, d, num_layers=3, batch_first=True, dropout=0.1)
        self.step_pos = nn.Parameter(torch.randn(MAX_S, 128) * 0.02)
        self.k_proj = nn.Linear(d_txt + 128, d)
        self.q_proj = nn.Linear(d, d)
        self.hold_head = nn.Linear(d, 1)
        self.mov_head = nn.Linear(d, 1)
        self.near_head = nn.Linear(d, len(NEAR_CLASSES))
        self.stage_head = nn.Linear(d, len(STAGES))

    def forward(self, x, emb, emb_mask):
        h, _ = self.gru(self.inp(x))                          # [B,L,d]
        B, S, _ = emb.shape
        k = self.k_proj(torch.cat([emb, self.step_pos[None, :S].expand(B, -1, -1)], -1))
        att = torch.einsum("bld,bsd->bls", self.q_proj(h), k) / (k.shape[-1] ** 0.5)
        att = att.masked_fill(~emb_mask[:, None, :], -1e9)    # [B,L,S] pointer logits
        return att, (self.hold_head(h).squeeze(-1), self.mov_head(h).squeeze(-1),
                     self.near_head(h), self.stage_head(h))


def losses(att, aux, step, hold, mov, near, stage, mask):
    hl, ml, nl, sl = aux
    m = mask.float()
    l_step = F.cross_entropy(att.flatten(0, 1), step.flatten(), ignore_index=-100)
    l_h = (F.binary_cross_entropy_with_logits(hl, hold, reduction="none") * m).sum() / m.sum()
    l_m = (F.binary_cross_entropy_with_logits(ml, mov, reduction="none") * m).sum() / m.sum()
    l_n = F.cross_entropy(nl.flatten(0, 1), near.flatten(), ignore_index=-100)
    l_s = F.cross_entropy(sl.flatten(0, 1), stage.flatten(), ignore_index=-100)
    return 2 * l_step + l_h + l_m + 0.5 * l_n + 0.5 * l_s


@torch.no_grad()
def evaluate(model, items):
    model.eval()
    step_ok = step_n = sub_ok = sub_n = 0
    hi_ = hp = hg = 0
    near_ok = near_n = stage_ok = stage_n = 0
    for task, ep in items:
        x, step, hold, mov, near, stage = load_ep(task, ep)
        emb = torch.from_numpy(STEP_EMB[task][:MAX_S])[None].to(DEVICE)
        em = torch.ones(1, emb.shape[1], dtype=torch.bool, device=DEVICE)
        att, (hl, ml, nl, sl) = model(torch.from_numpy(x)[None].to(DEVICE), emb, em)
        p_step = att[0].argmax(-1).cpu().numpy()
        ph = (torch.sigmoid(hl)[0].cpu().numpy() > 0.5)
        pn = nl[0].argmax(-1).cpu().numpy()
        ps = sl[0].argmax(-1).cpu().numpy()
        lab = step >= 0
        step_ok += (p_step[lab] == step[lab]).sum(); step_n += lab.sum()
        subs = [s["sub"] for s in STEP_META[task]][:MAX_S]
        gt_sub = np.array([subs[i] if i >= 0 else "" for i in np.clip(step, -1, MAX_S - 1)])
        pd_sub = np.array([subs[i] for i in p_step])
        sub_ok += (pd_sub[lab] == gt_sub[lab]).sum(); sub_n += lab.sum()
        hi_ += ((ph == 1) & (hold == 1)).sum(); hp += ph.sum(); hg += hold.sum()
        near_ok += (pn == near).sum(); near_n += len(near)
        stage_ok += (ps == stage).sum(); stage_n += len(stage)
    return dict(step_acc=round(float(step_ok / max(step_n, 1)), 4),
                subtask_acc=round(float(sub_ok / max(sub_n, 1)), 4),
                holding_f1=round(float(2 * hi_ / max(hp + hg, 1)), 4),
                near_acc=round(float(near_ok / near_n), 4),
                stage_acc=round(float(stage_ok / stage_n), 4))


def splits():
    train, val, seen_test = [], [], []
    for t in SEEN_TASKS:
        eps = eps_of(t)
        train += [(t, e) for e in eps[:85]]
        val += [(t, e) for e in eps[85:93]]
        seen_test += [(t, e) for e in eps[93:]]
    unseen = [(t, e) for t in UNSEEN_TASKS for e in eps_of(t)]
    return train, val, seen_test, unseen


def train():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tr, va, _, _ = splits()
    print(f"train {len(tr)} val {len(va)}")
    dl = torch.utils.data.DataLoader(EpisodeSet(tr), batch_size=24, shuffle=True,
                                     collate_fn=collate, num_workers=12)
    model = PlanCondNet().to(DEVICE)
    print("params:", round(sum(p.numel() for p in model.parameters()) / 1e6, 1), "M")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    best = -1
    for epoch in range(25):
        model.train()
        tot = 0
        for x, step, hold, mov, near, stage, mask, emb, em in dl:
            x, step, hold, mov, near, stage, mask, emb, em = (
                t.to(DEVICE) for t in (x, step, hold, mov, near, stage, mask, emb, em))
            att, aux = model(x, emb, em)
            loss = losses(att, aux, step, hold, mov, near, stage, mask)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sched.step()
        v = evaluate(model, va)
        print(f"epoch {epoch:02d} loss {tot/len(dl):.4f} val {json.dumps(v)}", flush=True)
        score = v["step_acc"] + v["holding_f1"]
        if score > best:
            best = score
            torch.save(model.state_dict(), os.path.join(CKPT, "graphmem_v2_plan.pt"))
    print("best", best)


def final_eval():
    model = PlanCondNet().to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(CKPT, "graphmem_v2_plan.pt"), weights_only=True))
    _, va, seen_test, unseen = splits()
    res = dict(val=evaluate(model, va), seen_test=evaluate(model, seen_test),
               unseen_tasks=evaluate(model, unseen),
               unseen_per_task={t: evaluate(model, [(t, e) for e in eps_of(t)])
                                for t in UNSEEN_TASKS})
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "graph_memory_metrics.json", "w") as handle:
        json.dump(res, handle, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    train() if sys.argv[1] == "train" else final_eval()
