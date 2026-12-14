"""R11 manifests: Track 2 train + every self-made fake family, capped per family so
no family dominates (CodecFake+: naive pooling collapses; cap + balance by decoder type).

Families (key prefix -> family): PSEUDO_{world,gl,melgl}, PSEUDO2_{lpc,worldvc,pv}, PSEUDONV_* -> hfg,
PSEUDOVOC_* -> vocos, PSEUDOCODEC_codec-*-q{1,2,4,8} -> one family per quantiser count, PSEUDOAM_* -> am-<vocoder>.
PSEUDOFSQ (25 Hz FSQ codec) is NOT included: it stays a held-out validation family.

  python training/data_gen/build_r11.py --cap-train 1500 --cap-dev 400
  -> data/manifests/r6/{train,dev}_pseudo_r11.csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
M = ROOT / "data/manifests"
SOURCES = ["pseudo", "pseudo2", "pseudonv", "pseudovoc", "pseudocodec", "pseudoam"]


def family(fid):
    p, v = re.match(r"^(PSEUDO[A-Z0-9]*)_([A-Za-z0-9-]+)_", fid).groups()
    if p == "PSEUDONV":
        return "hfg"
    if p == "PSEUDOVOC":
        return "vocos"
    if p == "PSEUDOCODEC":
        return "codec-" + v.split("-")[-1]  # quantiser count
    if p == "PSEUDOAM":
        return "am-" + v.split("-")[0]
    return v


def build(split, cap, seed=0, sources=SOURCES, out_name="pseudo_r11", exclude=()):
    base = pd.read_csv(M / f"{split}.csv")
    parts = [base]
    for s in sources:
        f = M / f"{s}_{split}.csv"
        if not f.exists():
            print("missing", f.name)
            continue
        d = pd.read_csv(f)[base.columns]
        d["_fam"] = d.file_id.map(family)
        d = d[~d.file_id.str.split("_").str[0].isin(exclude)]
        for fam, g in d.groupby("_fam"):
            parts.append(g.sample(min(cap, len(g)), random_state=seed).drop(columns="_fam"))
            print(split, s, fam, min(cap, len(g)))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(M / f"r6/{split}_{out_name}.csv", index=False)
    print(split, "rows", len(out), "real", int((out.label == "real").sum()), "fake", int((out.label == "fake").sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-train", type=int, default=1500)
    ap.add_argument("--cap-dev", type=int, default=400)
    ap.add_argument("--sources", nargs="*", default=SOURCES)
    ap.add_argument("--out", default="pseudo_r11")
    ap.add_argument("--exclude", nargs="*", default=[], help="key prefixes to drop, e.g. PSEUDO2 (LOFO twin)")
    a = ap.parse_args()
    for split, cap in (("dev", a.cap_dev), ("train", a.cap_train)):  # dev first: train file appearing = both ready
        build(split, cap, sources=a.sources, out_name=a.out, exclude=a.exclude)


if __name__ == "__main__":
    main()
