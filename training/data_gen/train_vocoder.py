"""From-scratch neural vocoders (HiFi-GAN V2-style, Vocos-style, RVQ codec) on Track 2 train REAL clips only
-> neural pseudo-fakes.

  python training/data_gen/train_vocoder.py --name hfg --hours 6     # -> work/vocoders/hfg/{g_<step>.pt, g_final.pt}
  python training/data_gen/vocode_neural.py --ckpts hfg/g_020000.pt,hfg/g_final.pt --split train --name pseudonv

A small vocoder trained from random initialisation on Track 2 train real speech gives neural-vocoder artefacts
(upsampling patterns, high-frequency noise texture, phase smoothing) that no DSP vocoder produces. No pretrained
weights. Dev real is never seen in training, so dev copy-synthesis is a held-out family.

Architecture (Kong et al. 2020, V2 sizes, re-timed for 16 kHz / 10 ms hop): 80-band log-mel (n_fft 1024, win 640,
hop 160, 0-8 kHz) -> conv_pre 128 -> 4 x [ConvTranspose up {5,4,4,2}, MRF (k 3/7/11, dil 1/3/5)] -> conv_post tanh.
Discriminators MPD (periods 2,3,5,7,11) + MSD (3 scales). LSGAN + 2 x feature matching + 45 x mel L1.
Segment 8000 samples, batch 16, AdamW 2e-4 (0.8, 0.99), lr decay 0.999 per 1k steps. fp32 (GAN + AMP is fragile).
Checkpoints every --save-every steps; resumes from last.pt.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, spectral_norm, weight_norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
SR, HOP, NFFT, WIN, NMEL = 16000, 160, 1024, 640, 80
WORK = Path(os.environ.get("VOCODER_DIR", ROOT / "work/vocoders"))


class Mel(nn.Module):
    def __init__(self, n_mels=NMEL):
        super().__init__()
        import torchaudio
        fb = torchaudio.functional.melscale_fbanks(NFFT // 2 + 1, 0.0, SR / 2, n_mels, SR, norm="slaney", mel_scale="slaney")
        self.register_buffer("fb", fb, persistent=False)
        self.register_buffer("win", torch.hann_window(WIN), persistent=False)

    def forward(self, x):  # x (B, T) -> (B, n_mels, T // HOP)
        p = (NFFT - HOP) // 2
        x = F.pad(x.unsqueeze(1), (p, p), mode="reflect").squeeze(1)
        s = torch.stft(x, NFFT, HOP, WIN, self.win, center=False, return_complex=True).abs()
        return torch.log(torch.clamp(s.transpose(1, 2) @ self.fb, min=1e-5)).transpose(1, 2)


def init_w(m):
    if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
        m.weight.data.normal_(0.0, 0.01)


class ResBlock(nn.Module):
    def __init__(self, ch, k, dil=(1, 3, 5)):
        super().__init__()
        self.c1 = nn.ModuleList([weight_norm(nn.Conv1d(ch, ch, k, 1, dilation=d, padding=(k * d - d) // 2)) for d in dil])
        self.c2 = nn.ModuleList([weight_norm(nn.Conv1d(ch, ch, k, 1, padding=(k - 1) // 2)) for _ in dil])
        self.apply(init_w)

    def forward(self, x):
        for a, b in zip(self.c1, self.c2):
            x = x + b(F.leaky_relu(a(F.leaky_relu(x, 0.1)), 0.1))
        return x

    def rm(self):
        for c in list(self.c1) + list(self.c2):
            remove_weight_norm(c)


class Generator(nn.Module):
    def __init__(self, ch=128, ups=(5, 4, 4, 2), ks=(10, 8, 8, 4), rk=(3, 7, 11), n_mels=NMEL):
        super().__init__()
        assert np.prod(ups) == HOP
        self.pre = weight_norm(nn.Conv1d(n_mels, ch, 7, 1, padding=3))
        self.ups, self.res = nn.ModuleList(), nn.ModuleList()
        for i, (u, k) in enumerate(zip(ups, ks)):
            ci, co = ch // 2 ** i, ch // 2 ** (i + 1)
            self.ups.append(weight_norm(nn.ConvTranspose1d(ci, co, k, u, padding=(k - u) // 2)))
            self.res.extend([ResBlock(co, r) for r in rk])
        self.post = weight_norm(nn.Conv1d(co, 1, 7, 1, padding=3))
        self.nk = len(rk)
        self.ups.apply(init_w)
        self.post.apply(init_w)

    def forward(self, m):
        x = self.pre(m)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, 0.1))
            x = sum(self.res[i * self.nk + j](x) for j in range(self.nk)) / self.nk
        return torch.tanh(self.post(F.leaky_relu(x))).squeeze(1)

    def rm(self):
        for m in [self.pre, self.post, *self.ups]:
            remove_weight_norm(m)
        for r in self.res:
            r.rm()


class ConvNeXt(nn.Module):
    def __init__(self, dim, inter):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1, self.pw2 = nn.Linear(dim, inter), nn.Linear(inter, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, x):
        y = self.norm(self.dw(x).transpose(1, 2))
        y = self.pw2(F.gelu(self.pw1(y))) * self.gamma
        return x + y.transpose(1, 2)


class VocosG(nn.Module):
    """Vocos-style (Siuzdenko 2023) iSTFT vocoder: ConvNeXt on mel frames -> log-magnitude + phase -> iSTFT.
    No upsampling layers, so its artefacts (frame-rate phase errors, iSTFT overlap texture) differ from HiFi-GAN's.
    F5-TTS ships a Vocos vocoder; CosyVoice's HiFT is an iSTFT hybrid."""

    def __init__(self, dim=384, inter=1152, n_layers=8, n_mels=NMEL, n_fft=640):
        super().__init__()
        self.n_fft = n_fft
        self.pre = nn.Conv1d(n_mels, dim, 7, padding=3)
        self.norm0 = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([ConvNeXt(dim, inter) for _ in range(n_layers)])
        self.norm1 = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_fft + 2)
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)

    def forward(self, m):
        x = self.norm0(self.pre(m).transpose(1, 2)).transpose(1, 2)
        for b in self.blocks:
            x = b(x)
        x = self.head(self.norm1(x.transpose(1, 2))).transpose(1, 2)  # (B, n_fft+2, T)
        mag, ph = x.chunk(2, 1)
        mag = torch.exp(mag).clamp(max=1e2)
        spec = torch.complex(mag * torch.cos(ph), mag * torch.sin(ph))
        return torch.istft(spec, self.n_fft, HOP, self.n_fft, self.win, center=True, length=m.shape[-1] * HOP)

    def rm(self):
        pass


class RVQ(nn.Module):
    """Residual VQ with EMA codebooks, dead-code restarts and quantiser dropout (SoundStream, Zeghidour 2021)."""

    def __init__(self, nq=8, k=1024, dim=128, decay=0.99):
        super().__init__()
        self.nq, self.k, self.decay = nq, k, decay
        self.register_buffer("cb", torch.randn(nq, k, dim) * 0.1)
        self.register_buffer("ema_n", torch.ones(nq, k))
        self.register_buffer("ema_w", self.cb.clone())
        self.n_use = nq

    def forward(self, z):  # z (B, dim, T)
        x = z.transpose(1, 2).reshape(-1, z.shape[1])
        res, out, commit = x, torch.zeros_like(x), 0.0
        nq = int(torch.randint(1, self.nq + 1, (1,))) if self.training else self.n_use
        for q in range(nq):
            cb = self.cb[q]
            idx = torch.cdist(res, cb).argmin(1)
            qv = cb[idx]
            if self.training:
                with torch.no_grad():
                    oh = F.one_hot(idx, self.k).type(res.dtype)
                    self.ema_n[q].mul_(self.decay).add_(oh.sum(0), alpha=1 - self.decay)
                    self.ema_w[q].mul_(self.decay).add_(oh.t() @ res, alpha=1 - self.decay)
                    n = self.ema_n[q]
                    n_s = (n + 1e-5) / (n.sum() + self.k * 1e-5) * n.sum()
                    self.cb[q].copy_(self.ema_w[q] / n_s.unsqueeze(1))
                    dead = n < 1e-3
                    if dead.any():
                        r = res[torch.randint(0, res.shape[0], (int(dead.sum()),), device=res.device)]
                        self.cb[q][dead] = r
                        self.ema_w[q][dead] = r
                        self.ema_n[q][dead] = 1.0
            commit = commit + F.mse_loss(res, qv.detach())
            out = out + qv
            res = res - qv.detach()
        out = x + (out - x).detach()  # straight-through
        return out.reshape(z.shape[0], z.shape[2], -1).transpose(1, 2), commit


class FSQ(nn.Module):
    """Finite scalar quantisation (Mentzer et al. 2023), single codebook like CosyVoice 2 (3^8 = 6561 codes) and
    Spark-TTS: project to len(levels) dims, bound with tanh, round to the level grid (straight-through), project back."""

    def __init__(self, dim=128, levels=(3, 3, 3, 3, 3, 3, 3, 3)):
        super().__init__()
        self.register_buffer("lv", torch.tensor(levels, dtype=torch.float32))
        self.pi = nn.Conv1d(dim, len(levels), 1)
        self.po = nn.Conv1d(len(levels), dim, 1)
        self.n_use = 1

    def forward(self, z):
        h = torch.tanh(self.pi(z)) * ((self.lv - 1) / 2).view(1, -1, 1)
        q = h + (torch.round(h) - h).detach()
        return self.po(q / ((self.lv - 1) / 2).view(1, -1, 1)), torch.zeros((), device=z.device)


class ResUnit(nn.Module):
    def __init__(self, ch, d, tr=False):
        super().__init__()
        self.c1 = weight_norm(nn.Conv1d(ch, ch, 7, padding=3 * d, dilation=d))
        self.c2 = weight_norm(nn.Conv1d(ch, ch, 1))

    def forward(self, x):
        return x + self.c2(F.elu(self.c1(F.elu(x))))


class CodecG(nn.Module):
    """SoundStream-style neural codec trained from scratch: conv encoder (strides 2,4,5,8 -> 50 Hz frames), 8 x 1024
    RVQ, mirrored decoder. Resynthesis at a fixed number of quantisers gives the codec-token artefact family of
    codec-LM TTS (CosyVoice tokens, FishSpeech, Spark-TTS, MaskGCT use neural-codec tokens). Input is the waveform."""
    takes_wave = True

    def __init__(self, ch=32, strides=(2, 4, 5, 8), dim=128, quant="rvq"):
        super().__init__()
        enc = [weight_norm(nn.Conv1d(1, ch, 7, padding=3))]
        c = ch
        for s in strides:
            enc += [ResUnit(c, 1), ResUnit(c, 3), ResUnit(c, 9), nn.ELU(),
                    weight_norm(nn.Conv1d(c, 2 * c, 2 * s, s, padding=(s + 1) // 2))]
            c *= 2
        enc += [nn.ELU(), weight_norm(nn.Conv1d(c, dim, 3, padding=1))]
        self.enc = nn.Sequential(*enc)
        self.rvq = FSQ(dim=dim) if quant == "fsq" else RVQ(dim=dim)
        dec = [weight_norm(nn.Conv1d(dim, c, 7, padding=3))]
        for s in reversed(strides):
            dec += [nn.ELU(), weight_norm(nn.ConvTranspose1d(c, c // 2, 2 * s, s, padding=s // 2 + s % 2, output_padding=s % 2)),
                    ResUnit(c // 2, 1), ResUnit(c // 2, 3), ResUnit(c // 2, 9)]
            c //= 2
        dec += [nn.ELU(), weight_norm(nn.Conv1d(c, 1, 7, padding=3))]
        self.dec = nn.Sequential(*dec)
        self.hop = int(np.prod(strides))
        self.commit = torch.tensor(0.0)

    def forward(self, x):  # x (B, T) waveform
        t = x.shape[-1]
        pad = (-t) % self.hop
        z = self.enc(F.pad(x, (0, pad)).unsqueeze(1))
        zq, self.commit = self.rvq(z)
        return torch.tanh(self.dec(zq)).squeeze(1)[:, :t]

    def rm(self):
        pass


def make_G(args):
    a = args if isinstance(args, dict) else vars(args)
    if a.get("arch", "hifigan") == "vocos":
        return VocosG()
    if a.get("arch") == "fsq":  # 25 Hz single-codebook FSQ codec (CosyVoice 2 / Spark-TTS style tokens)
        return CodecG(ch=16, strides=(2, 4, 5, 8, 2), quant="fsq")
    if a.get("arch") == "codec":
        g = CodecG()
        g.rvq.n_use = a.get("nq_use", 8)
        return g
    return Generator(a.get("ch", 128))


class DP(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        ch = [1, 32, 128, 512, 1024]
        self.cs = nn.ModuleList([weight_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3, 1), padding=(2, 0))) for i in range(4)])
        self.cs.append(weight_norm(nn.Conv2d(1024, 1024, (5, 1), 1, padding=(2, 0))))
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x):
        b, t = x.shape
        if t % self.p:
            x = F.pad(x, (0, self.p - t % self.p), mode="reflect")
        x = x.view(b, 1, -1, self.p)
        fm = []
        for c in self.cs:
            x = F.leaky_relu(c(x), 0.1)
            fm.append(x)
        x = self.post(x)
        fm.append(x)
        return x.flatten(1), fm


class DS(nn.Module):
    def __init__(self, sn=False):
        super().__init__()
        n = spectral_norm if sn else weight_norm
        spec = [(1, 128, 15, 1, 1), (128, 128, 41, 2, 4), (128, 256, 41, 2, 16), (256, 512, 41, 4, 16),
                (512, 1024, 41, 4, 16), (1024, 1024, 41, 1, 16), (1024, 1024, 5, 1, 1)]
        self.cs = nn.ModuleList([n(nn.Conv1d(i, o, k, s, groups=g, padding=k // 2)) for i, o, k, s, g in spec])
        self.post = n(nn.Conv1d(1024, 1, 3, 1, padding=1))

    def forward(self, x):
        x = x.unsqueeze(1)
        fm = []
        for c in self.cs:
            x = F.leaky_relu(c(x), 0.1)
            fm.append(x)
        x = self.post(x)
        fm.append(x)
        return x.flatten(1), fm


class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList([DP(p) for p in (2, 3, 5, 7, 11)])
        self.msd = nn.ModuleList([DS(True), DS(), DS()])
        self.pool = nn.AvgPool1d(4, 2, padding=2)

    def forward(self, x):
        outs = [d(x) for d in self.mpd]
        for i, d in enumerate(self.msd):
            if i:
                x = self.pool(x.unsqueeze(1)).squeeze(1)
            outs.append(d(x))
        return outs


def load_real(split):
    from add26.data.bank import Bank
    man = pd.read_csv(ROOT / "data/manifests" / f"{split}.csv")
    real = man[man.label == "real"].file_id.tolist()
    bank = Bank(ROOT / "data/cache" / f"audio_{split}")
    clips = []
    for fid in real:
        r = bank.key2row[fid]
        o, n = bank.index.offset.iat[r], bank.index.length.iat[r]
        clips.append(np.asarray(bank.mm[o:o + n], dtype=np.float32) / 32768.0)
    return real, clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="hfg")
    ap.add_argument("--hours", type=float, default=5.0, help="wall-clock budget; stops cleanly and keeps last.pt")
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seg", type=int, default=8000)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=["hifigan", "vocos", "codec", "fsq"], default="hifigan")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = WORK / a.name
    out.mkdir(parents=True, exist_ok=True)
    _, clips = load_real("train")
    clips = [c for c in clips if len(c) > a.seg + 2 * HOP]
    lens = np.array([len(c) for c in clips], dtype=np.float64)
    prob = lens / lens.sum()
    print(f"train real clips usable: {len(clips)}, {lens.sum() / SR / 3600:.2f} h", flush=True)
    dev = torch.device("cuda")
    G, D, mel = make_G(a).to(dev), Disc().to(dev), Mel().to(dev)
    og = torch.optim.AdamW(G.parameters(), 2e-4, betas=(0.8, 0.99))
    od = torch.optim.AdamW(D.parameters(), 2e-4, betas=(0.8, 0.99))
    step = 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"]); og.load_state_dict(ck["og"]); od.load_state_dict(ck["od"])
        step = ck["step"]
        print("resumed at step", step, flush=True)

    def batch():
        idx = rng.choice(len(clips), a.batch, p=prob)
        xs = []
        for i in idx:
            c = clips[i]
            s = rng.integers(0, len(c) - a.seg)
            x = c[s:s + a.seg]
            g = 10 ** (rng.uniform(-6, 3) / 20) * 0.95 / max(1e-4, np.abs(x).max())
            xs.append(np.clip(x * min(g, 30.0), -1, 1))
        return torch.from_numpy(np.stack(xs)).to(dev)

    def save(path):  # atomic: a kill during the write never leaves a truncated last.pt
        tmp = Path(str(path) + ".tmp")
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "og": og.state_dict(), "od": od.state_dict(),
                    "step": step, "args": vars(a)}, tmp)
        os.replace(tmp, path)

    t0, last_log = time.time(), time.time()
    last_ck = time.time()
    G.train(); D.train()
    while step < a.max_steps and time.time() - t0 < a.hours * 3600:
        x = batch()
        m = mel(x)
        y = (G(x) if getattr(G, "takes_wave", False) else G(m))[:, : x.shape[1]]
        # D step
        od.zero_grad(set_to_none=True)
        ld = 0.0
        for (rr, _), (rf, _) in zip(D(x), D(y.detach())):
            ld = ld + torch.mean((1 - rr) ** 2) + torch.mean(rf ** 2)
        ld.backward()
        od.step()
        # G step
        og.zero_grad(set_to_none=True)
        lmel = F.l1_loss(mel(y), m)
        dr, df = D(x), D(y)
        ladv = sum(torch.mean((1 - f) ** 2) for f, _ in df)
        lfm = sum(F.l1_loss(b, a_.detach()) for (_, fa), (_, fb) in zip(dr, df) for a_, b in zip(fa, fb))
        lg = ladv + 2 * lfm + 45 * lmel + (G.commit if getattr(G, "takes_wave", False) else 0.0)
        lg.backward()
        og.step()
        step += 1
        if step % 1000 == 0:
            for o in (og, od):
                for pg in o.param_groups:
                    pg["lr"] *= 0.999
        if time.time() - last_log > 120 or step == 1:
            last_log = time.time()
            print(f'{{"step": {step}, "mel_l1": {lmel.item():.4f}, "d": {ld.item():.3f}, "adv": {ladv.item():.3f}, '
                  f'"fm": {lfm.item():.3f}, "h": {(time.time() - t0) / 3600:.2f}}}', flush=True)
        if step % a.save_every == 0:
            torch.save({"G": G.state_dict(), "step": step, "args": vars(a)}, out / f"g_{step:06d}.pt")
            save(out / "last.pt")
            last_ck = time.time()
        elif time.time() - last_ck > 1200:  # 11-28: a reboot / watchdog kill loses at most 20 min (was up to 10k steps)
            save(out / "last.pt")
            last_ck = time.time()
    save(out / "last.pt")
    torch.save({"G": G.state_dict(), "step": step, "args": vars(a)}, out / "g_final.pt")
    print("done at step", step, "->", out, flush=True)


if __name__ == "__main__":
    main()
