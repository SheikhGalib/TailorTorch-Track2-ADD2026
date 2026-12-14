"""3-channel phase-aware STFT frontend (Log-Magnitude + Modified Group Delay + Instantaneous Frequency Deviation).

Designed for ADD 2026 Track 2 Rank 2 (from-scratch non-mel forensic detector):
- Ch 0: Log-Magnitude STFT (n_fft=512, win=25ms, hop=10ms), per-bin CMN + per-clip std norm.
- Ch 1: Cepstrally-smoothed Modified Group Delay (MGD, alpha=0.4, gamma=0.9, lifter=12),
        with centered time-weighted window, per-bin CMN + per-clip std norm + clamp [-5, 5].
- Ch 2: Baseband Instantaneous Frequency Deviation (IFD, atan2(X[t]*conj(X[t-1])*carrier) / pi in [-1, 1]).

All three channels are mathematically invariant to smooth LTI microphone/device impulse responses H(f):
- |H(f)| adds a constant offset to Ch 0 -> removed by per-bin CMN.
- -d(angle H)/df adds a constant group-delay offset to Ch 1 -> removed by per-bin CMN.
- angle H(f) cancels identically in X[t]*conj(X[t-1]) for Ch 2 -> invariant before normalization.
"""
import math

import torch
import torch.nn as nn

SR = 16000


class PhaseMGD(nn.Module):
    """Waveform (B, T_wav) -> 3-channel (B, 3, F, T_frames) tensor."""

    def __init__(self, n_fft=512, win_ms=25, hop_ms=10, gamma=0.9, alpha=0.4, lifter=12, max_bins=None):
        super().__init__()
        self.n_fft = int(n_fft)
        self.win_len = int(round(SR * win_ms / 1000.0))
        self.hop_len = int(round(SR * hop_ms / 1000.0))
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.lifter = int(lifter)
        n_bins = self.n_fft // 2 + 1
        self.max_bins = int(max_bins or n_bins)
        assert 1 <= self.max_bins <= n_bins
        self.out_dim = self.max_bins
        self.in_chans = 3

        hann = torch.hann_window(self.win_len, dtype=torch.float32)
        ramp = (torch.arange(self.win_len, dtype=torch.float32) - (self.win_len - 1) / 2.0) / float(self.win_len)
        win_n = hann * ramp
        self.register_buffer("win", hann, persistent=False)
        self.register_buffer("win_n", win_n, persistent=False)

        # Symmetric low-time cepstral lifter mask of length n_fft
        lifter_mask = torch.zeros(self.n_fft, dtype=torch.float32)
        L = max(1, min(self.lifter, self.n_fft // 2))
        lifter_mask[:L] = 1.0
        if L > 1:
            lifter_mask[-(L - 1):] = 1.0
        self.register_buffer("lifter_mask", lifter_mask.view(1, self.n_fft, 1), persistent=False)

        # Deterministic carrier phase advance exp(-j * 2*pi * k * hop / n_fft) for baseband IFD
        k = torch.arange(self.max_bins, dtype=torch.float32)
        theta = -2.0 * math.pi * k * (self.hop_len / float(self.n_fft))
        self.register_buffer("carr_re", torch.cos(theta).view(1, self.max_bins, 1), persistent=False)
        self.register_buffer("carr_im", torch.sin(theta).view(1, self.max_bins, 1), persistent=False)

    def forward(self, x):
        # Always compute complex STFT + phase math in fp32 for AMP stability
        with torch.autocast("cuda", enabled=False):
            xf = x.float()
            # Per-clip RMS guard so MGD's S^(2*gamma) dynamic range is scale-independent
            rms = xf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
            xf = xf / rms

            X = torch.stft(xf, n_fft=self.n_fft, hop_length=self.hop_len, win_length=self.win_len,
                           window=self.win, center=True, return_complex=True)  # (B, n_bins, T)
            Y = torch.stft(xf, n_fft=self.n_fft, hop_length=self.hop_len, win_length=self.win_len,
                           window=self.win_n, center=True, return_complex=True)  # (B, n_bins, T)

            mag = X.abs().clamp(min=1e-6)
            log_mag = torch.log(mag)

            # Cepstrally-smoothed magnitude envelope S(k, t) over full n_fft//2+1 spectrum
            cep = torch.fft.irfft(log_mag, n=self.n_fft, dim=1)
            log_S = torch.fft.rfft(cep * self.lifter_mask, n=self.n_fft, dim=1).real
            S = torch.exp(log_S.clamp(-12.0, 12.0))

            # Truncate to max_bins if requested
            X = X[:, : self.max_bins]
            Y = Y[:, : self.max_bins]
            log_mag = log_mag[:, : self.max_bins]
            S = S[:, : self.max_bins]

            # Ch 0: Log-Magnitude with per-bin CMN + per-clip std norm
            ch0 = log_mag - log_mag.mean(dim=-1, keepdim=True)
            ch0 = (ch0 / (ch0.std(dim=(1, 2), keepdim=True) + 1e-5)).clamp(-5.0, 5.0)

            # Ch 1: Modified Group Delay (Murthy & Yegnanarayana)
            tau_num = X.real * Y.real + X.imag * Y.imag
            mgd_raw = tau_num / (S.pow(2.0 * self.gamma) + 1e-6)
            mgd = torch.sign(mgd_raw) * (mgd_raw.abs() + 1e-8).pow(self.alpha)
            ch1 = mgd - mgd.mean(dim=-1, keepdim=True)
            ch1 = (ch1 / (ch1.std(dim=(1, 2), keepdim=True) + 1e-5)).clamp(-5.0, 5.0)

            # Ch 2: Baseband Instantaneous Frequency Deviation (IFD) in [-1, 1]
            if X.shape[-1] > 1:
                xr1, xi1 = X.real[:, :, 1:], X.imag[:, :, 1:]
                xr0, xi0 = X.real[:, :, :-1], X.imag[:, :, :-1]
                # Cross-spectrum P = X[t] * conj(X[t-1])
                pr = xr1 * xr0 + xi1 * xi0
                pi = xi1 * xr0 - xr1 * xi0
                # Baseband rotation by exp(-j 2*pi*k*hop/n_fft)
                br = pr * self.carr_re - pi * self.carr_im
                bi = pr * self.carr_im + pi * self.carr_re
                # Mask near-silent cross-power frames to 0 so atan2 never emits random noise on digital zeros
                pmag = (br * br + bi * bi).sqrt()
                ifd_body = torch.where(pmag > 1e-10, torch.atan2(bi, br) / math.pi, torch.zeros_like(br))
                ch2 = torch.cat([torch.zeros_like(ifd_body[:, :, :1]), ifd_body], dim=-1)
            else:
                ch2 = torch.zeros_like(ch0)

            return torch.stack([ch0, ch1, ch2], dim=1)  # (B, 3, F, T)
