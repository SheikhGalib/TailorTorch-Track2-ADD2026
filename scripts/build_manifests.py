"""Build the manifests the pipeline reads (data/manifests/*.csv) from the official ADD 2026 Track 2 release.

  python scripts/build_manifests.py --eval-dir <...>/track2_test_datasets       -> data/manifests/eval.csv
  python scripts/build_manifests.py --train-root <...>/track2_training_datasets -> data/manifests/{train,dev}.csv

--train-root must hold train/, dev/ and labels/{train,dev}_labels.jsonl (the official layout). dev.csv is only needed to
re-derive the fusion thresholds (scripts/fuse.py --calibrate); train.csv only for training. No audio is copied.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/manifests"


def info(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    m = x.mean(1)
    return dict(path=str(Path(path).resolve()), sr=sr, channels=x.shape[1], n_samples=len(m), duration=len(m) / sr,
                rms_db=float(20 * np.log10(np.sqrt((m ** 2).mean()) + 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", help="folder with the evaluation wavs (searched recursively)")
    ap.add_argument("--train-root", help="official training release (train/, dev/, labels/)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.eval_dir:
        files = sorted(Path(a.eval_dir).rglob("*.wav"))
        with ThreadPoolExecutor(16) as ex:
            df = pd.DataFrame(list(ex.map(info, files)))
        df.insert(0, "file_id", [Path(p).stem for p in df.path])
        assert df.file_id.is_unique, "duplicate file names"
        assert (df.sr == 16000).all(), "all clips must be 16 kHz"
        df.to_csv(OUT / "eval.csv", index=False)
        print("eval", len(df), "clips ->", OUT / "eval.csv")
    if a.train_root:
        raw = Path(a.train_root)
        for split in ("train", "dev"):
            lab = pd.DataFrame([json.loads(l) for l in open(raw / "labels" / f"{split}_labels.jsonl")])[["file_id", "label"]]
            lab["target"] = (lab.label == "real").astype(int)  # 1 = real: higher score = more real
            with ThreadPoolExecutor(16) as ex:
                meta = pd.DataFrame(list(ex.map(info, [raw / split / f"{f}.wav" for f in lab.file_id])))
            df = pd.concat([lab, meta], axis=1).assign(split=split)
            df.to_csv(OUT / f"{split}.csv", index=False)
            print(split, len(df), df.label.value_counts().to_dict(), "->", OUT / f"{split}.csv")


if __name__ == "__main__":
    main()
