"""12-02: copy-synthesis of ADD train/dev real clips through the BigVGAN vocoder inside Qwen2.5-Omni token2wav
(part of the allowed Omni LM checkpoint; same component already used by omni_tts_gen.py).
real wav -> log-mel (80, 24 kHz, hop 240) -> Omni BigVGAN -> 24 kHz wav -> 16 kHz. Output = vocoded fake with the
real speaker, text, prosody and channel kept, so only vocoder artifacts differ (Wang & Yamagishi 2023 recipe)."""
import argparse, glob, json, os, sys, numpy as np, torch, soundfile as sf, librosa, pandas as pd
from safetensors import safe_open
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniToken2WavBigVGANModel
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniBigVGANConfig

def load_voc(model="Qwen/Qwen2.5-Omni-3B", device="cpu"):
    from huggingface_hub import snapshot_download
    src = snapshot_download(model)
    cfg = json.load(open(f"{src}/config.json"))["token2wav_config"]["bigvgan_config"]
    m = Qwen2_5OmniToken2WavBigVGANModel(Qwen2_5OmniBigVGANConfig(**cfg))
    idx = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
    pre = "token2wav.code2wav_bigvgan_model."
    sd = {}
    for shard in sorted({v for k, v in idx.items() if k.startswith(pre)}):
        with safe_open(f"{src}/{shard}", "pt") as f:
            for k in f.keys():
                if k.startswith(pre): sd[k[len(pre):]] = f.get_tensor(k).float()
    miss = m.load_state_dict(sd, strict=False)
    assert not miss.missing_keys, miss.missing_keys[:5]
    return m.eval().to(device)

def logmel(y24, n_fft=1024, win=1024, fmax=8000, hop=240):
    S = np.abs(librosa.stft(y24, n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True))
    mb = librosa.filters.mel(sr=24000, n_fft=n_fft, n_mels=80, fmin=0, fmax=fmax)
    return np.log(np.clip(mb @ S, 1e-5, None)).astype(np.float32)

@torch.no_grad()
def vocode(m, y16, device="cpu", **kw):
    y24 = librosa.resample(y16, orig_sr=16000, target_sr=24000)
    mel = torch.from_numpy(logmel(y24, **kw))[None].to(device)
    w = m(mel).numpy().astype(np.float32)
    return librosa.resample(w, orig_sr=24000, target_sr=16000)

def mrstft(a, b):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]; d = 0
    for nf in (512, 1024, 2048):
        A = np.abs(librosa.stft(a, n_fft=nf)); B = np.abs(librosa.stft(b, n_fft=nf))
        d += np.mean(np.abs(np.log(A + 1e-5) - np.log(B + 1e-5)))
    return d / 3

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--src"); ap.add_argument("--split", default="train"); ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=5); ap.add_argument("--out", default="omnivoc_train_a")
    ap.add_argument("--n-fft", type=int, default=1024); ap.add_argument("--win", type=int, default=1024)
    ap.add_argument("--fmax", type=float, default=8000); ap.add_argument("--device", default="cpu")
    ap.add_argument("--root", default=os.environ.get("OMNITTS_DIR", str(Path(__file__).resolve().parents[2] / "data/omnitts")))
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    m = load_voc(device=a.device)
    df = pd.read_csv(a.src)
    df = df[(df.label == "real") & (df.split == a.split) & (df.duration.between(1.0, 12.0))] if "split" in df else df[df.label == "real"]
    if a.probe:
        rows = df.sample(6, random_state=0)
        for nf, wn, fm in [(1024, 1024, 8000), (1024, 1024, 12000), (960, 960, 8000), (1920, 1920, 8000), (1024, 1024, None), (2048, 960, 8000)]:
            ds = [mrstft(y, vocode(m, y, a.device, n_fft=nf, win=wn, fmax=fm)) for y in (librosa.load(p, sr=16000)[0] for p in rows.path)]
            print(nf, wn, fm, "mrstft", round(float(np.mean(ds)), 4), flush=True)
        sys.exit()
    rows = df.sample(min(a.n, len(df)), random_state=a.seed)
    si, sk = map(int, a.shard.split("/")); rows = rows.iloc[si::sk]
    od = f"{a.root}/{a.out}"; os.makedirs(od, exist_ok=True)
    man = f"data/manifests/{a.out}.csv"; done = set(pd.read_csv(man).src_id) if os.path.exists(man) else set()
    out = []
    for i, r in enumerate(rows.itertuples()):
        if r.file_id in done: continue
        y = librosa.load(r.path, sr=16000)[0]
        w = vocode(m, y, a.device, n_fft=a.n_fft, win=a.win, fmax=a.fmax)
        w = w * (np.abs(y).max() / max(np.abs(w).max(), 1e-6))  # keep the source peak level
        fid = f"OMNIVOC_{a.out}_{len(done) + len(out):05d}"; p = f"{od}/{fid}.wav"; sf.write(p, w, 16000)
        out.append(dict(file_id=fid, label="fake", target=0, path=p, sr=16000, channels=1, n_samples=len(w), duration=len(w) / 16000,
                        rms_db=float(20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-9)), peak=float(np.abs(w).max()), md5="", split=a.split, src_id=r.file_id))
        if len(out) % 100 == 0:
            pd.DataFrame(out).to_csv(man + ".part", index=False); print(len(out), "clips", flush=True)
    old = pd.read_csv(man) if os.path.exists(man) else None
    pd.concat([x for x in (old, pd.DataFrame(out)) if x is not None]).to_csv(man, index=False); print("done", len(out))
