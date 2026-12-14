"""Model factory: waveform (B, T) -> (embedding, logits[B, 2]); logit 1 = genuine."""
import torch
import torch.nn as nn

from ..features.frontends import SpecAugment, build_frontend
from .backbones import BACKBONES


class FreqMixStyle(nn.Module):
    """Freq-MixStyle (Kim et al. 2022; Schmid et al.): with prob p per batch, mix per-frequency-bin mean/std (over time)
    between random pairs of training examples (lambda ~ Beta(alpha, alpha)). Training only; identity in eval, so each
    eval file is still scored independently. Input (B, F, T)."""

    def __init__(self, p=0.4, alpha=0.4, eps=1e-6):
        super().__init__()
        self.p, self.alpha, self.eps = p, alpha, eps

    def forward(self, x):
        if not self.training or torch.rand(1).item() > self.p or x.shape[0] < 2:
            return x
        mu = x.mean(-1, keepdim=True)
        sig = (x.var(-1, keepdim=True) + self.eps).sqrt()
        xn = (x - mu.detach()) / sig.detach()
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((x.shape[0], 1, 1)).to(x)
        perm = torch.randperm(x.shape[0], device=x.device)
        mu2, sig2 = lam * mu + (1 - lam) * mu[perm], lam * sig + (1 - lam) * sig[perm]
        return xn * sig2.detach() + mu2.detach()


class SpecModel(nn.Module):
    """side_dim > 0: per-frame side channels (B, side_dim, T) (e.g. DSP F0/formant tracks) are concatenated to the
    spectral features after SpecAugment (member E)."""

    def __init__(self, frontend_cfg, model_cfg, specaug_cfg=None, side_dim=0, fms_cfg=None, rfn_cfg=None):
        super().__init__()
        self.frontend = build_frontend(frontend_cfg)
        self.rfn = RFN(**rfn_cfg) if rfn_cfg else None
        self.specaug = SpecAugment(**specaug_cfg) if specaug_cfg else None
        self.fms = FreqMixStyle(**fms_cfg) if fms_cfg else None
        cfg = dict(model_cfg)
        self.side_dim = side_dim
        in_chans = getattr(self.frontend, "in_chans", 1)
        if in_chans != 1:
            assert side_dim == 0, "multi-channel frontend does not support side_dim"
            assert fms_cfg is None and rfn_cfg is None, "multi-channel frontend does not support fms_cfg or rfn_cfg"
            cfg["in_chans"] = in_chans
        self.backbone = BACKBONES[cfg.pop("type")](in_dim=self.frontend.out_dim + side_dim, **cfg)

    def forward(self, wav, side=None):
        x = self.frontend(wav)
        if self.rfn is not None:
            x = self.rfn(x)
        if self.fms is not None:
            x = self.fms(x)
        if self.training and self.specaug is not None:
            x = self.specaug(x)
        if self.side_dim:
            if side is None:
                side = x.new_zeros(x.shape[0], self.side_dim, x.shape[-1])
            T = x.shape[-1]
            side = side[..., :T].to(x.dtype)
            if side.shape[-1] < T:
                side = torch.nn.functional.pad(side, (0, T - side.shape[-1]), mode="replicate")
            x = torch.cat([x, side], 1)
        return self.backbone(x)


class RawModel(nn.Module):
    """Raw-waveform models (AASIST)."""

    def __init__(self, model_cfg):
        super().__init__()
        cfg = dict(model_cfg)
        kind = cfg.pop("type")
        if kind == "aasist":
            from .aasist import Model as AASIST
            d = dict(first_conv=128, filts=[70, [1, 32], [32, 32], [32, 64], [64, 64]], gat_dims=[64, 32],
                     pool_ratios=[0.5, 0.7, 0.5, 0.5], temperatures=[2.0, 2.0, 100.0, 100.0])
            d.update(cfg)
            self.net = AASIST(d)
        else:
            raise ValueError(kind)

    def forward(self, wav):
        return self.net(wav)


class CosineHead(nn.Module):
    """AM-softmax head: logits = scale * cos(x, w_c) (no bias). The margin is applied in the loss (train.py)."""

    def __init__(self, din, n=2, scale=15.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n, din) * 0.01)
        self.scale = scale

    def forward(self, x):
        return self.scale * torch.nn.functional.linear(torch.nn.functional.normalize(x.float(), dim=1),
                                                       torch.nn.functional.normalize(self.weight.float(), dim=1))


class RFN(nn.Module):
    """Relaxed frequency-wise normalisation (Kim et al. 2022): lam * LayerNorm(x) + (1 - lam) * per-clip frequency-wise
    instance norm (each bin over time). Per clip only (no batch/eval statistics), train and eval alike. Input (B, F, T)."""

    def __init__(self, lam=0.5, eps=1e-5):
        super().__init__()
        self.lam, self.eps = lam, eps

    def forward(self, x):
        ifn = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + self.eps)
        ln = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + self.eps)
        return self.lam * ln + (1 - self.lam) * ifn


class OCHead(nn.Module):
    """OC-softmax head (Zhang 2021): one direction w for the REAL class; cos = cos(x, w).
    Returns logits [-s*cos/2, s*cos/2] so logit_genuine - logit_fake = s*cos (scoring code unchanged).
    The one-class loss lives in train.py (loss.type: ocsoftmax)."""

    def __init__(self, din, scale=20.0, centers=1):
        super().__init__()
        # centers > 1 (SAMO-style multi-centre real class): cos = max over K real directions, so several real
        # sub-populations (corpora / devices) can each have their own compact cluster
        self.weight = nn.Parameter(torch.randn(centers, din) * 0.25)
        self.scale = scale

    def forward(self, x):
        c = torch.nn.functional.linear(torch.nn.functional.normalize(x.float(), dim=1),
                                       torch.nn.functional.normalize(self.weight.float(), dim=1)).max(1, keepdim=True).values
        return torch.cat([-c, c], 1) * (self.scale / 2)


def _final_linear(model):
    host = model.backbone if hasattr(model, "backbone") else model.net
    for name in ("fc", "out_layer"):
        if isinstance(getattr(host, name, None), (nn.Linear, CosineHead, OCHead)):
            return host, name
    raise ValueError("no final linear layer found")


def build_model(cfg):
    m = cfg["model"]
    if m["type"] in BACKBONES:
        model = SpecModel(cfg["frontend"], m, cfg.get("specaug"), (cfg.get("side") or {}).get("dim", 0), cfg.get("fms"),
                          cfg.get("rfn"))
    else:
        model = RawModel(m)
    head = cfg.get("head")
    if head and head.get("type") == "cosine":
        host, name = _final_linear(model)
        old = getattr(host, name)
        setattr(host, name, CosineHead(old.in_features if isinstance(old, nn.Linear) else old.weight.shape[1],
                                       2, head.get("scale", 15.0)))
    if head and head.get("type") == "oc":
        host, name = _final_linear(model)
        old = getattr(host, name)
        setattr(host, name, OCHead(old.in_features if isinstance(old, nn.Linear) else old.weight.shape[1],
                                   head.get("scale", 20.0), head.get("centers", 1)))
    return model
