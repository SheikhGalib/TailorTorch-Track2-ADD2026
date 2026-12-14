"""Build packed SSD banks of external NON-speech augmentation audio (ADD 2026 rule 4).

Input (read-only, env EXTERNAL_DIR, default data/external): {musan,rirs_noises}/extracted/
Output: data/cache/ext_noise_v2.{npy,csv} + ext_noise_v2_meta.csv (kind: noise|music)  [v1 'ext_noise' = before the voice screens]
        data/cache/ext_rir.{npy,csv}   + ext_rir_meta.csv   (kind: real_rir|sim_rir)

Compliance filters (external speech is forbidden):
  * MUSAN `speech/` subset             -> excluded entirely
  * MUSAN `music/` with vocals != "N"  -> excluded (ANNOTATIONS column 3)
  * RIRS_NOISES isotropic noise recordings and pointsource_noises -> excluded; only impulse responses kept.

  python training/data_gen/prepare_external.py --only rir
  python training/data_gen/prepare_external.py --only noise
  python training/data_gen/prepare_external.py --only h2      # H2 hedge banks + held-out stress banks (below)

H2 banks (sources resampled to 16 kHz). Every 3rd file (sorted) is HELD OUT
for robustness stress tests (scripts/make_stress.py) and never used for training:
  data/cache/ext_dir[_test]     MicIRP microphone impulse responses (micirp.blogspot.com, CC BY-SA)
  data/cache/ext_rir_mit[_test] MIT IR Survey, 270 real-world RIRs (mcdermottlab.mit.edu, CC BY 4.0)
  data/cache/ext_music_mn[_test] MusicNet instrumental classical recordings (Zenodo 5120004, CC BY 4.0; all ensembles
                                are instrumental per musicnet_metadata.csv), 60 s per file
  data/cache/ext_noise_h2       MUSAN voice-screened noise + instrumental music (ext_noise_v2) + MusicNet train part
"""
import argparse
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from add26.data.bank import pack  # noqa: E402

EXT = Path(os.environ.get("EXTERNAL_DIR", ROOT / "data/external"))
CACHE = ROOT / "data/cache"


VOICE_TITLES = re.compile(r"(?i)applause|audience|crowd|church|city|centre|people|voice|party|restaurant|cafe|market|"
                          r"school|cheer|laugh|talk|chatter|baby|cry|cough|sneeze|scream|yell|kid|child|station")


def musan_noise_excluded(noise_dir):
    """Noise files that may contain human voice (rule: no external speech) -> excluded.
    free-sound: the 37 files MUSAN's own ANNOTATIONS list as 'Background noises' (ambient scenes, can hold indistinct voices).
    sound-bible: titles in LICENSE that suggest people (e.g. Audience Applause, Football Crowd, Sunday Church Ambiance,
    City Ambiance)."""
    out = set()
    for ann in noise_dir.rglob("ANNOTATIONS"):
        out |= {ln.strip() for ln in ann.read_text().splitlines() if ln.strip().startswith("noise-")}
    for lic in noise_dir.rglob("LICENSE"):
        cur = None
        for ln in lic.read_text(errors="ignore").splitlines():
            ln = ln.strip()
            if ln.startswith("noise-"):
                cur = ln
            elif ln.startswith("Title:") and cur and VOICE_TITLES.search(ln):
                out.add(cur)
    return out


SCREEN = ROOT / "training/data_gen/lists/musan_noise_voice_flagged.txt"  # training/data_gen/screen_voice.py (Praat F0 screen)


def musan_rows(base):
    excl = musan_noise_excluded(base / "noise")
    if SCREEN.exists():  # 2nd, stricter pass: speech-like periodicity found by Praat (RULES.md: no background babble)
        n0 = len(excl)
        excl |= set(SCREEN.read_text().split())
        print(f"MUSAN noise: +{len(excl) - n0} excluded by the Praat voice screen")
    allp = sorted((base / "noise").rglob("*.wav"))
    rows = [dict(path=str(p), kind="noise") for p in allp if p.stem not in excl]
    print(f"MUSAN noise: kept {len(rows)} / {len(allp)}, excluded {len(allp) - len(rows)} possibly containing voices")
    n_vocal = n_ok = 0
    for ann in sorted((base / "music").rglob("ANNOTATIONS")):
        for line in ann.read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            if parts[2].upper() != "N":
                n_vocal += 1
                continue
            p = ann.parent / f"{parts[0]}.wav"
            if p.exists():
                rows.append(dict(path=str(p), kind="music"))
                n_ok += 1
    assert not any("/speech/" in r["path"] for r in rows)
    print(f"MUSAN: speech subset excluded; music kept {n_ok}, excluded {n_vocal} with vocals")
    return rows


def rir_rows(base, n_sim, seed=0):
    real = [dict(path=str(p), kind="real_rir") for p in sorted((base / "real_rirs_isotropic_noises").glob("*.wav"))
            if "noise" not in p.name.lower()]
    sim = sorted((base / "simulated_rirs").rglob("*.wav"))
    random.Random(seed).shuffle(sim)
    return real + [dict(path=str(p), kind="sim_rir") for p in sim[:n_sim]]


def build(name, rows, max_sec):
    df = pd.DataFrame(rows)
    srs = {sf.info(p).samplerate for p in df.path.sample(min(200, len(df)), random_state=0)}
    assert srs == {16000}, f"unexpected sample rates {srs}"
    idx = pack(df.path.tolist(), CACHE / name, max_sec=max_sec)
    df["length"] = idx.length.values
    df.to_csv(CACHE / f"{name}_meta.csv", index=False)
    print(name, len(df), df.groupby("kind").length.agg(["size", lambda x: round(x.sum() / 16000 / 3600, 2)])
          .rename(columns={"<lambda_0>": "hours"}).to_dict("index"))


def split_holdout(paths):
    paths = sorted(paths)
    return [p for i, p in enumerate(paths) if i % 3], [p for i, p in enumerate(paths) if i % 3 == 0]


def build_resampled(name, rows, max_sec, ir=False, workers=8):
    """Like build() but for any sample rate / bit depth: float read -> mono -> resample to 16 kHz -> int16 bank."""
    from concurrent.futures import ThreadPoolExecutor
    from math import gcd

    from scipy import signal

    def read(p):
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        x = x.mean(1)
        if max_sec:
            x = x[: int(max_sec * sr)]
        if sr != 16000:
            g = gcd(16000, sr)
            x = signal.resample_poly(x, 16000 // g, sr // g)
        if ir:  # direct path onward, unit peak
            x = x[np.argmax(np.abs(x)):]
        pk = np.abs(x).max() + 1e-9
        if ir or pk > 1:  # IRs to unit-ish peak; other audio only if it would clip (level is irrelevant: SNR mixing)
            x = x * (0.9 / pk)
        return (np.clip(x, -1, 1) * 32767).astype(np.int16)

    df = pd.DataFrame(rows)
    with ThreadPoolExecutor(workers) as ex:
        arrs = list(ex.map(read, df.path.tolist()))
    lens = np.array([len(a) for a in arrs])
    np.save(CACHE / f"{name}.npy", np.concatenate(arrs))
    pd.DataFrame({"key": df.path, "offset": np.concatenate([[0], np.cumsum(lens)[:-1]]), "length": lens}) \
        .to_csv(CACHE / f"{name}.csv", index=False)
    df["length"] = lens
    df.to_csv(CACHE / f"{name}_meta.csv", index=False)
    print(name, len(df), "files", round(lens.sum() / 16000 / 3600, 2), "h")


def build_h2(max_sec):
    import shutil
    dirs = list((EXT / "micirp/archives").glob("*.wav"))
    mit = [p for p in (EXT / "mit_ir/extracted/Audio").rglob("*.wav") if not p.name.startswith("._")]
    mn = list((EXT / "musicnet/extracted").rglob("*.wav"))
    for name, paths, kind, ir, ms in (("ext_dir", dirs, "mic_ir", True, 1.0), ("ext_rir_mit", mit, "mit_rir", True, 1.0),
                                      ("ext_music_mn", mn, "music", False, max_sec)):
        if not paths:
            print("missing source for", name)
            continue
        tr, te = split_holdout(paths)
        build_resampled(name, [dict(path=str(p), kind=kind) for p in tr], ms, ir)
        build_resampled(f"{name}_test", [dict(path=str(p), kind=kind) for p in te], ms, ir)
    if (CACHE / "ext_music_mn.npy").exists():  # merged training noise bank: MUSAN (voice-free) + MusicNet train part
        from add26.data.bank import Bank
        a, b = Bank(str(CACHE / "ext_noise_v2")), Bank(str(CACHE / "ext_music_mn"))
        ma, mb = pd.read_csv(CACHE / "ext_noise_v2_meta.csv"), pd.read_csv(CACHE / "ext_music_mn_meta.csv")
        arrs = [a.get(i) for i in range(len(a))] + [b.get(i) for i in range(len(b))]
        arrs = [(np.asarray(x) * (32767 if np.asarray(x).dtype.kind == "f" else 1)).astype(np.int16) for x in arrs]
        lens = np.array([len(x) for x in arrs])
        np.save(CACHE / "ext_noise_h2.npy", np.concatenate(arrs))
        meta = pd.concat([ma, mb], ignore_index=True)
        pd.DataFrame({"key": meta.path, "offset": np.concatenate([[0], np.cumsum(lens)[:-1]]), "length": lens}) \
            .to_csv(CACHE / "ext_noise_h2.csv", index=False)
        meta.assign(length=lens).to_csv(CACHE / "ext_noise_h2_meta.csv", index=False)
        print("ext_noise_h2", meta.kind.value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["rir", "noise", "h2"])
    ap.add_argument("--musan", default=str(EXT / "musan/extracted/musan"))
    ap.add_argument("--rirs", default=str(EXT / "rirs_noises/extracted/RIRS_NOISES"))
    ap.add_argument("--n-sim-rir", type=int, default=10000)
    ap.add_argument("--max-noise-sec", type=float, default=60.0, help="truncate long music/noise files")
    a = ap.parse_args()
    if a.only in (None, "rir"):
        build("ext_rir", rir_rows(Path(a.rirs), a.n_sim_rir), max_sec=1.0)
    if a.only in (None, "noise"):
        build("ext_noise_v2", musan_rows(Path(a.musan)), max_sec=a.max_noise_sec)
    if a.only in (None, "h2"):
        build_h2(a.max_noise_sec)


if __name__ == "__main__":
    main()
