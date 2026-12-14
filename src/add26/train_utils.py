"""Optimiser helpers: SAM / ASAM wrapper, EMA, multi-crop scoring."""
import numpy as np
import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .data.dataset import multi_crop, side_tensor


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimisation (Foret 2021); adaptive=True gives ASAM (Kwon 2021)."""

    def __init__(self, params, base_optimizer_cls, rho=0.05, adaptive=False, **kw):
        defaults = dict(rho=rho, adaptive=adaptive, **kw)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kw)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self):
        grad_norm = torch.norm(torch.stack([
            ((torch.abs(p) if g["adaptive"] else 1.0) * p.grad).norm(2)
            for g in self.param_groups for p in g["params"] if p.grad is not None]), 2)
        for g in self.param_groups:
            scale = g["rho"] / (grad_norm + 1e-12)
            for p in g["params"]:
                if p.grad is None:
                    continue
                e_w = (torch.pow(p, 2) if g["adaptive"] else 1.0) * p.grad * scale
                p.add_(e_w)
                self.state[p]["e_w"] = e_w

    @torch.no_grad()
    def second_step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if "e_w" in self.state[p]:
                    p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()

    def step(self, closure=None):
        raise RuntimeError("use first_step/second_step")


@torch.no_grad()
def bn_recalibrate(model, loader, device, n_batches=50):
    """Re-estimate BatchNorm running statistics for the (EMA) weights actually used at test time: cumulative averages
    over n_batches training batches, train mode, no SpecAugment, no gradient. EMA-averaged buffers do not match EMA
    weights for AASIST (sinc conv + abs + max-pool before first_bn): dev EER 37.5 -> 18.6 on 300 files."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    spec = getattr(model, "specaug", None)
    if spec is not None:
        model.specaug = None
    model.train()
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            model(batch[0].to(device, non_blocking=True))
    if spec is not None:
        model.specaug = spec
    for m in bns:
        m.momentum = 0.1
    model.eval()


def make_ema(model, decay):
    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True)


@torch.no_grad()
def score_full(model, dataset, device, max_sec=10.0, min_sec=1.0, frame_norm=None, max_batch=32):
    """Single pass over each file's full length (first max_sec s; clips shorter than min_sec are repeat-padded).
    Eval mode; files of IDENTICAL length are stacked into one batch (no padding, no cross-file statistics),
    so every file is still scored independently."""
    model.eval()
    mx, mn = int(max_sec * 16000), int(min_sec * 16000)
    groups, rows = {}, []

    def run(items):
        x = torch.stack([it[1] for it in items]).to(device, non_blocking=True)
        kw = {}
        if items[0][3] is not None:
            kw["side"] = torch.stack([it[3] for it in items]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, logits = model(x, **kw)
        d = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
        rows.extend((it[0], float(v), it[2]) for it, v in zip(items, d))

    for i in range(len(dataset)):
        item = dataset[i]
        wav, target, fid = item[:3]
        x = wav[:mx]
        if x.numel() < mn:
            x = x.repeat(mn // max(x.numel(), 1) + 1)[:mn]
        side = None
        if len(item) > 3:  # side channels: track of the (truncated / repeat-padded) audio actually scored
            side = torch.from_numpy(side_tensor(item[3], frame_norm, x.numel(), wav.numel()))
        g = groups.setdefault(x.numel(), [])
        g.append((fid, x, target, side))
        if len(g) >= max_batch:
            run(g)
            groups[x.numel()] = []
    for g in groups.values():
        if g:
            run(g)
    order = {fid: k for k, fid in enumerate(dataset.df.file_id)}
    rows.sort(key=lambda r: order[r[0]])
    return pd.DataFrame(rows, columns=["file_id", "score", "target"])


def score_cfg(model, dataset, cfg, device, pool="mean", win_sec=None, hop_ratio=0.5):
    """Scoring as configured: eval.mode 'full' (single pass) or default multi-crop at the training crop length."""
    ev = cfg.get("eval") or {}
    if ev.get("mode") == "full":
        fn = cfg.get("_frame_norm")
        fn = (np.array(fn[0], np.float32), np.array(fn[1], np.float32)) if fn else None
        return score_full(model, dataset, device, ev.get("max_sec", 10.0), ev.get("min_sec", 1.0), fn)
    return score_dataset(model, dataset, int((win_sec or cfg["data"].get("crop_sec", 4.0)) * 16000), device,
                         max_batch=cfg["train"].get("eval_batch", 128), hop_ratio=hop_ratio, pool=pool)


@torch.no_grad()
def score_dataset(model, dataset, crop_samples, device, max_batch=128, hop_ratio=0.5, pool="mean"):
    """Multi-crop scoring. Score = mean over crops of (logit_genuine - logit_fake). Returns DataFrame.
    Crops from consecutive files are packed into shared batches (each file still scored independently)."""
    model.eval()
    meta, owner, buf, sums = [], [], [], {}

    def flush():
        if not buf:
            return
        x = torch.cat(buf).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, logits = model(x)
        logits = logits.float()
        d = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        for k, v in zip(owner, d):
            sums.setdefault(k, []).append(v)
        buf.clear()
        owner.clear()

    n_buf = 0
    for i in range(len(dataset)):
        wav, target, fid = dataset[i]
        crops = multi_crop(wav, crop_samples, hop_ratio)
        meta.append((fid, target))
        if n_buf + len(crops) > max_batch:
            flush()
            n_buf = 0
        buf.append(crops)
        owner.extend([i] * len(crops))
        n_buf += len(crops)
    flush()
    def topk(v, q=0.25):  # mean of the most-fake q share of windows (lowest genuine-minus-fake)
        v = np.sort(np.asarray(v))
        return float(v[: max(1, int(np.ceil(q * len(v))))].mean())

    rows = [(fid, float(np.mean(sums[i])), topk(sums[i]), len(sums[i]), t) for i, (fid, t) in enumerate(meta)]
    df = pd.DataFrame(rows, columns=["file_id", "score_mean", "score_top25", "n_win", "target"])
    df.insert(1, "score", df["score_top25" if pool == "top25" else "score_mean"])
    return df
