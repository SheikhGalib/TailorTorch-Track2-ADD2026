"""OTTS training manifest = R11 + the OMNITTS fakes, each OMNITTS row repeated 4 times.

  python training/data_gen/build_otts.py     -> data/manifests/r6/train_otts.csv

The S36b members used 1,120 OMNITTS clips: all 900 of omnitts_train_a and the first 220 of omnitts_train_b (the shard
that existed when the manifest was built; omnitts_train_b was still being generated). OMNITTS_B_FIRST reproduces that.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "data/manifests"
OMNITTS_B_FIRST = 220

base = pd.read_csv(M / "r6/train_pseudo_r11.csv")
a = pd.read_csv(M / "omnitts_train_a.csv")[base.columns]
b = pd.read_csv(M / "omnitts_train_b.csv")[base.columns].head(OMNITTS_B_FIRST)
o = pd.concat([a, b], ignore_index=True)
out = pd.concat([base] + [o] * 4, ignore_index=True)
out.to_csv(M / "r6/train_otts.csv", index=False)
print("R11", len(base), "+ OMNITTS", len(o), "x 4 ->", len(out), "rows")
