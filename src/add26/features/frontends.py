"""GPU feature front-ends (waveform (B, T) -> (B, F, frames)), with optional SpecAugment during training."""
import torch
import torch.nn as nn
import torchaudio

SR = 16000


class SpecAugment(nn.Module):
    def __init__(self, freq_mask=8, time_mask=20, n_freq=2, n_time=2):
        super().__init__()
        self.f = nn.ModuleList([torchaudio.transforms.FrequencyMasking(freq_mask, iid_masks=True) for _ in range(n_freq)])
        self.t = nn.ModuleList([torchaudio.transforms.TimeMasking(time_mask, iid_masks=True) for _ in range(n_time)])

    def forward(self, x):  # (B, F, T) or (B, C, F, T)
        if x.dim() == 4:
            # Synchronized F/T masking across all C channels so no channel leaks masked regions
            B, C, F, T = x.shape
            mask = torch.ones((B, 1, F, T), dtype=x.dtype, device=x.device)
            for m in [*self.f, *self.t]:
                mask = m(mask)
            return x * mask
        x = x.unsqueeze(1)
        for m in [*self.f, *self.t]:
            x = m(x)
        return x.squeeze(1)


class LogMel(nn.Module):
    def __init__(self, n_mels=80, win_ms=25, hop_ms=10, n_fft=512, f_max=8000):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            SR, n_fft=n_fft, win_length=int(SR * win_ms / 1000), hop_length=int(SR * hop_ms / 1000),
            n_mels=n_mels, f_max=f_max, window_fn=torch.hamming_window)
        self.out_dim = n_mels

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            m = torch.log(self.mel(x.float()) + 1e-6)
        return m - m.mean(-1, keepdim=True)  # per-utterance CMN


class LinearSpec(nn.Module):
    """Log-magnitude STFT; a long window (e.g. 64 ms) gives harmonic / F0 resolution."""

    def __init__(self, win_ms=64, hop_ms=10, n_fft=1024, max_bins=None):
        super().__init__()
        self.spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, win_length=int(SR * win_ms / 1000),
                                                      hop_length=int(SR * hop_ms / 1000), power=2,
                                                      window_fn=torch.hamming_window)
        self.max_bins = max_bins or n_fft // 2 + 1
        self.out_dim = self.max_bins

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            s = torch.log(self.spec(x.float())[:, : self.max_bins] + 1e-6)
        return s - s.mean(-1, keepdim=True)


class LFCC(nn.Module):
    """LFCC + delta + delta-delta (IPAD / ASVspoof style)."""

    def __init__(self, n_lfcc=20, n_filter=70, win_ms=20, hop_ms=10, n_fft=512, deltas=True):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(
            SR, n_filter=n_filter, n_lfcc=n_lfcc,
            speckwargs=dict(n_fft=n_fft, win_length=int(SR * win_ms / 1000), hop_length=int(SR * hop_ms / 1000),
                            window_fn=torch.hamming_window))
        self.deltas = deltas
        self.out_dim = n_lfcc * (3 if deltas else 1)

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            c = self.lfcc(x.float())
            if self.deltas:
                d1 = torchaudio.functional.compute_deltas(c)
                c = torch.cat([c, d1, torchaudio.functional.compute_deltas(d1)], 1)
        return c


class CQT(nn.Module):
    """Log-magnitude constant-Q transform by direct convolution with complex time-domain kernels (Brown 1991 /
    nnAudio-style, no learned weights). Bin k: f_k = fmin * 2^(k/bpo), window length Q * SR / f_k (Hann), hop 10 ms.
    Frame count = T // hop + 1 (centred), like the STFT front-ends."""

    def __init__(self, fmin=30.0, bins_per_octave=24, n_bins=192, hop_ms=10, max_len=None):
        super().__init__()
        import numpy as np
        Q = 1.0 / (2 ** (1.0 / bins_per_octave) - 1)
        freqs = fmin * 2.0 ** (np.arange(n_bins) / bins_per_octave)
        lens = np.ceil(Q * SR / freqs).astype(int)
        L = int(max_len or lens.max())
        L += 1 - L % 2
        ker = np.zeros((n_bins, L), dtype=np.complex64)
        for k, (f, n) in enumerate(zip(freqs, np.minimum(lens, L))):
            t = np.arange(n) - (n - 1) / 2
            w = np.hanning(n) / n
            s = (L - n) // 2
            ker[k, s:s + n] = w * np.exp(2j * np.pi * f * t / SR)
        self.register_buffer("kr", torch.from_numpy(ker.real.copy()).unsqueeze(1), persistent=False)
        self.register_buffer("ki", torch.from_numpy(ker.imag.copy()).unsqueeze(1), persistent=False)
        self.hop, self.pad = int(SR * hop_ms / 1000), L // 2
        self.out_dim = n_bins

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            x = torch.nn.functional.pad(x.float().unsqueeze(1), (self.pad, self.pad))
            re = torch.nn.functional.conv1d(x, self.kr, stride=self.hop)
            im = torch.nn.functional.conv1d(x, self.ki, stride=self.hop)
            c = torch.log(re ** 2 + im ** 2 + 1e-8)
        return c - c.mean(-1, keepdim=True)


from .phase_frontend import PhaseMGD

FRONTENDS = {"logmel": LogMel, "linspec": LinearSpec, "lfcc": LFCC, "cqt": CQT, "phasemgd": PhaseMGD}


def build_frontend(cfg):
    cfg = dict(cfg)
    return FRONTENDS[cfg.pop("type")](**cfg)
