"""Pack Track 2 train/dev audio into SSD banks: data/cache/audio_{split}.npy/.csv (int16, key = file_id).

  python training/data_gen/cache_audio.py            # ~0.9 GB total
Datasets use the bank automatically when it exists (falls back to reading the wav path).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from add26.data.bank import Bank, pack  # noqa: E402

for split in ("train", "dev"):
    man = pd.read_csv(ROOT / "data/manifests" / f"{split}.csv")
    idx = pack(man.path.tolist(), ROOT / "data/cache" / f"audio_{split}", keys=man.file_id.tolist())
    assert (idx.length.values == man.n_samples.values).all(), "length mismatch vs manifest"
    b = Bank(ROOT / "data/cache" / f"audio_{split}")
    print(split, len(b), f"{idx.length.sum() / 16000 / 3600:.2f} h", "check", b.get(0)[:3])
