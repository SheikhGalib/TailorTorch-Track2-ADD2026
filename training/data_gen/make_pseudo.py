"""Pseudo-fakes: REAL Track 2 clips re-synthesised by hand-written DSP vocoders, labelled fake.

  python training/data_gen/make_pseudo.py --split train   # -> data/cache/audio_pseudo_train.{npy,csv} + data/manifests/pseudo_train.csv
  python training/data_gen/make_pseudo.py --split dev

Vocoded bona fide speech as extra fake data teaches "vocoder / re-synthesis artefacts = fake" independently of the
generators in the training set (Wang & Yamagishi, ICASSP 2023) and places fakes next to the real cluster. Only Track 2
audio and no learned model (WORLD is a DSP vocoder; Griffin-Lim and the mel pseudo-inverse are signal processing).
Each real clip gets ONE vocoder (round robin over a seeded permutation), level matched to the source clip.
Keys: PSEUDO_<vocoder>_<file_id>.
Vocoders:
  world   pyworld DIO+StoneMask F0, CheapTrick envelope, D4C aperiodicity, 5 ms frames, plain resynthesis
  gl      |STFT| (n_fft 512, hop 128) -> Griffin-Lim, 16-64 iterations (phase artefacts)
  melgl   80-band log-mel (n_fft 1024, hop 256, like TTS acoustic features) -> pseudo-inverse -> Griffin-Lim 32 it
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
SR = 16000
VOCODERS = ("world", "gl", "melgl")


def world(x, rng):
    import warnings
    warnings.filterwarnings("ignore")
    import pyworld as pw
    xd = x.astype(np.float64)
    f0, t = pw.dio(xd, SR, frame_period=5.0)
    f0 = pw.stonemask(xd, f0, t, SR)
    sp = pw.cheaptrick(xd, f0, t, SR)
    ap = pw.d4c(xd, f0, t, SR)
    return pw.synthesize(f0, sp, ap, SR, frame_period=5.0)


def _gl(mag, n_fft, hop, n_iter, rng):
    """Griffin-Lim with a random initial phase (numpy)."""
    from scipy.signal import istft, stft
    ang = np.exp(2j * np.pi * rng.random(mag.shape))
    y = None
    for _ in range(n_iter):
        _, y = istft(mag * ang, fs=SR, nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
        _, _, S = stft(y, fs=SR, nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
        S = S[:, :mag.shape[1]]
        if S.shape[1] < mag.shape[1]:
            S = np.pad(S, ((0, 0), (0, mag.shape[1] - S.shape[1])))
        ang = np.exp(1j * np.angle(S))
    _, y = istft(mag * ang, fs=SR, nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
    return y


def gl(x, rng):
    from scipy.signal import stft
    _, _, S = stft(x, fs=SR, nperseg=512, noverlap=512 - 128, nfft=512)
    return _gl(np.abs(S), 512, 128, int(rng.integers(16, 65)), rng)


def _mel_fb(n_fft, n_mels):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    freqs = np.linspace(0, SR / 2, n_fft // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    return fb


def melgl(x, rng):
    from scipy.signal import stft
    n_fft, hop = 1024, 256
    _, _, S = stft(x, fs=SR, nperseg=n_fft, noverlap=n_fft - hop, nfft=n_fft)
    fb = _mel_fb(n_fft, 80)
    mel = fb @ np.abs(S)
    mag = np.clip(np.linalg.pinv(fb) @ mel, 0, None)
    return _gl(mag, n_fft, hop, 32, rng)


# ---- held-out vocoders (pseudo2, 2026-11-27): never in R6 training; test of generalisation to unseen resynthesis ----
def lpc(x, rng):
    """Order-20 LPC per 25 ms frame (Hann, 50 % OLA); excitation = glottal-like pulse train at the WORLD F0 when voiced,
    white noise when unvoiced (a classic source-filter / LPC vocoder)."""
    import warnings
    warnings.filterwarnings("ignore")
    import librosa
    import pyworld as pw
    from scipy.signal import lfilter
    xd = x.astype(np.float64)
    f0, t = pw.dio(xd, SR, frame_period=5.0)
    f0 = pw.stonemask(xd, f0, t, SR)
    n, hop, order = 400, 200, 20
    win = np.hanning(n)
    y = np.zeros(len(x) + n)
    phase = 0.0
    for st in range(0, max(1, len(x) - n), hop):
        fr = xd[st:st + n] * win
        g = np.sqrt(np.mean(fr ** 2) + 1e-12)
        if g < 1e-6:
            continue
        try:
            A = librosa.lpc(fr + 1e-9 * rng.standard_normal(n), order=order)
        except Exception:
            continue
        ff = f0[min(len(f0) - 1, (st + n // 2) // 80)]
        if ff > 0:
            e = np.zeros(n)
            per = SR / ff
            k = phase
            while k < n:
                e[int(k)] = 1.0
                k += per * (1 + 0.01 * rng.standard_normal())
            phase = k - n + hop if k - n + hop > 0 else 0.0
        else:
            e = rng.standard_normal(n)
        out = lfilter([1.0], A, e)
        out *= g / (np.sqrt(np.mean(out ** 2)) + 1e-12)
        y[st:st + n] += out * win
    return y[:len(x)]


def worldvc(x, rng):
    """WORLD with a voice-conversion style edit: F0 shifted by +-2-5 semitones and the spectral envelope frequency-warped
    by alpha in +-[0.05, 0.12] (formant shift), then resynthesised."""
    import warnings
    warnings.filterwarnings("ignore")
    import pyworld as pw
    xd = x.astype(np.float64)
    f0, t = pw.dio(xd, SR, frame_period=5.0)
    f0 = pw.stonemask(xd, f0, t, SR)
    sp = pw.cheaptrick(xd, f0, t, SR)
    ap = pw.d4c(xd, f0, t, SR)
    semi = rng.uniform(2, 5) * rng.choice([-1, 1])
    alpha = rng.uniform(0.05, 0.12) * rng.choice([-1, 1])
    nb = sp.shape[1]
    src = np.clip(np.arange(nb) * (1 + alpha), 0, nb - 1)
    sp2 = np.stack([np.interp(src, np.arange(nb), r) for r in sp])
    return pw.synthesize(f0 * 2 ** (semi / 12), sp2, ap, SR, frame_period=5.0)


def pv(x, rng):
    """Phase vocoder: time-stretch by r in [0.8, 1.25] (n_fft 1024, hop 256), then resample back to the input length
    (pitch moves by 1/r, timing preserved): phasiness / transient smearing artefacts."""
    import librosa
    from scipy.signal import resample
    r = rng.uniform(0.8, 1.25)
    y = librosa.effects.time_stretch(x.astype(np.float32), rate=r, n_fft=1024, hop_length=256)
    return resample(y, len(x))


FNS = {"world": world, "gl": gl, "melgl": melgl, "lpc": lpc, "worldvc": worldvc, "pv": pv}


def work(args):
    key, x, voc, seed = args
    rng = np.random.default_rng(seed)
    x = x.astype(np.float64) / 32768.0
    y = FNS[voc](x, rng)
    y = np.asarray(y, dtype=np.float64)[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    r0, r1 = np.sqrt(np.mean(x ** 2) + 1e-12), np.sqrt(np.mean(y ** 2) + 1e-12)
    y = y * (r0 / r1)
    peak = np.abs(y).max()
    if peak > 0.99:
        y *= 0.99 / peak
    return key, np.round(y * 32767).astype(np.int16)


def main():
    from add26.data.bank import Bank
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--vocoders", default=",".join(VOCODERS), help="comma list; pseudo2 = lpc,worldvc,pv")
    ap.add_argument("--name", default="pseudo", help="output prefix: data/cache/audio_<name>_<split>, manifests/<name>_<split>.csv")
    a = ap.parse_args()
    man = pd.read_csv(ROOT / "data/manifests" / f"{a.split}.csv")
    real = man[man.label == "real"].reset_index(drop=True)
    if a.limit:
        real = real.head(a.limit)
    rng = np.random.default_rng(a.seed if a.name == "pseudo" else a.seed + 7)
    perm = rng.permutation(len(real))
    vocs = a.vocoders.split(",")
    voc = np.array(vocs)[perm % len(vocs)]
    bank = Bank(ROOT / "data/cache" / f"audio_{a.split}")
    tagp = "PSEUDO" if a.name == "pseudo" else a.name.upper()
    jobs = [(f"{tagp}_{v}_{fid}", bank.mm[bank.index.offset.iat[bank.key2row[fid]]:][:bank.index.length.iat[bank.key2row[fid]]].copy(),
             v, a.seed * 100003 + i) for i, (fid, v) in enumerate(zip(real.file_id, voc))]
    out, keys = [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (k, y) in enumerate(ex.map(work, jobs, chunksize=8)):
            keys.append(k); out.append(y)
            if (i + 1) % 500 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    lens = np.array([len(y) for y in out])
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    pre = ROOT / "data/cache" / f"audio_{a.name}_{a.split}"
    np.save(f"{pre}.npy", np.concatenate(out))
    pd.DataFrame({"key": keys, "offset": offs, "length": lens}).to_csv(f"{pre}.csv", index=False)
    rows = real.copy()
    rows["file_id"] = keys
    rows["label"], rows["target"] = "fake", 0
    rows["path"] = "bank:" + rows["file_id"]
    rows["vocoder"] = voc
    rows["src_id"] = real.file_id
    rows.to_csv(ROOT / "data/manifests" / f"{a.name}_{a.split}.csv", index=False)
    print("wrote", pre, len(keys), {v: int((voc == v).sum()) for v in vocs})


if __name__ == "__main__":
    main()
