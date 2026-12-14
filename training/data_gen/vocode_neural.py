"""Copy-synthesis of Track 2 REAL clips through from-scratch neural vocoders -> neural pseudo-fakes.

  python training/data_gen/vocode_neural.py --ckpts hfg/g_020000.pt,hfg/g_final.pt --split train --name nv
  -> data/cache/audio_nv_<split>.{npy,csv}, data/manifests/nv_<split>.csv  (keys NV_<vocoder>_<file_id>)

Each real clip gets ONE checkpoint (round robin over a seeded permutation), level-matched to the source like
make_pseudo.py. The vocoder name is "<run>-<step>", so early (artefact-rich) and late checkpoints are separate families
in member_eval's per-vocoder recall. Checkpoint paths are relative to work/vocoders (env VOCODER_DIR).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from train_vocoder import HOP, WORK, Mel, make_G  # noqa: E402


def am2_mel(m, rng):
    """11-30: stronger generic TTS-like acoustic model on log-mel: wider smoothing ranges on the whole mel axis, and (70 %)
    background removal: frames far below the clip's speech level are pulled towards a low constant floor. All parameters are
    generic ranges fixed before any score was seen; not fitted to data/manifests/tts_local."""
    import torch.nn.functional as F
    y = am_mel(m, rng)
    if rng.random() < 0.6:  # second smoothing pass
        y = am_mel(y, rng)
    if rng.random() < 0.7:
        e = y.mean(1, keepdim=True)
        hi = torch.quantile(e, 0.9)
        gate = torch.sigmoid((e - (hi - rng.uniform(3.0, 5.0))) * 3.0)
        floor = y.min() + rng.uniform(0.0, 1.0)
        y = gate * y + (1 - gate) * torch.minimum(y, floor + 0.3 * (y - floor))
    return y


def am_mel(m, rng):
    """m (1, n_mel, T) log-mel. Gaussian smoothing (time sigma 0.8-2 frames, frequency sigma 0.3-1.5 bins, stronger
    in the upper half of the mel axis) blended with the original, then linear time-warp by 0.9-1.1."""
    import torch.nn.functional as F
    st, sf_ = rng.uniform(0.8, 2.0), rng.uniform(0.3, 1.5)

    def kern(s):
        r = max(1, int(3 * s))
        k = torch.exp(-torch.arange(-r, r + 1, dtype=m.dtype, device=m.device) ** 2 / (2 * s * s))
        return k / k.sum(), r
    kt, rt = kern(st)
    kf, rf = kern(sf_)
    x = m.unsqueeze(1)  # (1,1,F,T)
    x = F.conv2d(F.pad(x, (rt, rt, 0, 0), mode="replicate"), kt.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, rf, rf), mode="replicate"), kf.view(1, 1, -1, 1)).squeeze(1)
    w = torch.linspace(0.3, 1.0, m.shape[1], device=m.device).view(1, -1, 1)  # more smoothing at high mel bins
    y = (1 - w) * m + w * x
    T2 = max(8, int(round(m.shape[2] * rng.uniform(0.9, 1.1))))
    return F.interpolate(y, size=T2, mode="linear", align_corners=True)


@torch.no_grad()
def main():
    from add26.data.bank import Bank
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--name", default="nv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--am", action="store_true",
                    help="pseudo acoustic model: smooth the log-mel over time/frequency (over-smoothing of TTS acoustic "
                         "models) and time-warp it 0.9-1.1x before vocoding ")
    ap.add_argument("--am2", action="store_true", help="stronger TTS-like mel (over-smoothing x1-2 + clean background); not used by S36b")
    a = ap.parse_args()
    dev = torch.device("cuda")
    mel = Mel().to(dev)
    gens = {}
    for c in a.ckpts.split(","):
        c, _, nq = c.partition("@")  # codec checkpoints: path@<n quantisers>, e.g. codec/g_final.pt@2
        if not (WORK / c).exists():  # unattended runs: a run that stopped early has no g_<step>.pt -> latest saved one
            alts = sorted((WORK / c).parent.glob("g_0*.pt")) or sorted((WORK / c).parent.glob("g_final.pt"))
            if not alts:
                sys.exit(f"no checkpoint for {c}")
            print(f"{c} missing -> using {alts[len(alts) // 2].name}", flush=True)
            c = str(alts[len(alts) // 2].relative_to(WORK))
        ck = torch.load(WORK / c, map_location=dev)
        args = dict(ck["args"], **({"nq_use": int(nq)} if nq else {}))
        g = make_G(args).to(dev)
        g.load_state_dict(ck["G"])
        g.rm()
        g.eval()
        key = f"{Path(c).parent.name}-{ck['step'] // 1000}k" + (f"-q{nq}" if nq else "")
        while key in gens:
            key += "b"
        gens[key] = g
    names = list(gens)
    man = pd.read_csv(ROOT / "data/manifests" / f"{a.split}.csv")
    real = man[man.label == "real"].reset_index(drop=True)
    if a.limit:
        real = real.head(a.limit)
    rng = np.random.default_rng(a.seed + 11)
    voc = np.array(names)[rng.permutation(len(real)) % len(names)]
    bank = Bank(ROOT / "data/cache" / f"audio_{a.split}")
    out, keys = [], []
    tag = a.name.upper()
    for i, (fid, v) in enumerate(zip(real.file_id, voc)):
        r = bank.key2row[fid]
        o, n = bank.index.offset.iat[r], bank.index.length.iat[r]
        x = np.asarray(bank.mm[o:o + n], dtype=np.float32) / 32768.0
        pad = (-len(x)) % HOP
        xt = torch.from_numpy(np.pad(x, (0, pad))).to(dev).unsqueeze(0)
        g = gens[v]
        if getattr(g, "takes_wave", False):
            y = g(xt)[0, : len(x)]
        elif a.am or a.am2:
            y = g((am2_mel if a.am2 else am_mel)(mel(xt), rng))[0]
        else:
            y = g(mel(xt))[0, : len(x)]
        y = y.float().cpu().numpy().astype(np.float64)
        if len(y) < len(x) and not (a.am or a.am2):
            y = np.pad(y, (0, len(x) - len(y)))
        r0, r1 = np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12), np.sqrt(np.mean(y ** 2) + 1e-12)
        y *= r0 / r1
        pk = np.abs(y).max()
        if pk > 0.99:
            y *= 0.99 / pk
        keys.append(f"{tag}_{v}_{fid}")
        out.append(np.round(y * 32767).astype(np.int16))
        if (i + 1) % 500 == 0:
            print(i + 1, "/", len(real), flush=True)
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
    print("wrote", pre, len(keys), {v: int((voc == v).sum()) for v in names})


if __name__ == "__main__":
    main()
