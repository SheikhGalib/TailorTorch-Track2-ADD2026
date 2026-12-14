"""Fuse the member scores into the final S36b decision (score averaging with dev-only normalisation).

  python scripts/fuse.py --set eval        -> work/fused_eval.csv (file_id, Z, label)

Per member k: z_k = (s_k - thr_k) / scale_k with thr_k and scale_k frozen from the official dev set (system/fusion.json).
The CNN ensemble is itself the mean z of its five CNNs. Final Z = mean over the five S36b members; real iff Z > 0.
Every clip is fused on its own; no statistic comes from the evaluation set.

  python scripts/fuse.py --calibrate       -> system/fusion_recalibrated.json from work/*/scores/dev.csv
  (re-derives the thresholds when the members were re-trained; use it with --fusion system/fusion_recalibrated.json)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def member_scores(name, kind, split):
    d = ROOT / ("work/cnn" if kind == "cnn" else "work/lm") / name / "scores" / f"{split}.csv"
    return pd.read_csv(d).set_index("file_id")


def fuse(fus, split):
    cnn = fus["cnn_ensemble"]["members"]
    zs = []
    for name, p in fus["members"].items():
        if p["kind"] == "cnn_ensemble":
            z = [((member_scores(k, "cnn", split).score - q["thr"]) / q["scale"]).rename(k) for k, q in cnn.items()]
            s = pd.concat(z, axis=1).sum(axis=1) / len(z)
        else:
            s = member_scores(name, "lm", split).score
        zs.append(((s - p["thr"]) / p["scale"]).rename(name))
    Z = pd.concat(zs, axis=1)
    assert not Z.isna().any().any(), "a member is missing scores for some clips"
    return Z.sum(axis=1) / Z.shape[1]


def calibrate(fus):
    """thr = midpoint of dev real p1 and dev fake p99; scale = median(dev real) - thr (floored at 1e-3)."""
    def stats(s, t, thr=None):
        r, f = s[t == 1], s[t == 0]
        thr = float((np.percentile(r, 1) + np.percentile(f, 99)) / 2) if thr is None else thr
        return {"thr": thr, "scale": max(float(np.median(r)) - thr, 1e-3)}
    out = json.loads(json.dumps(fus))
    for k in out["cnn_ensemble"]["members"]:
        d = member_scores(k, "cnn", "dev")
        out["cnn_ensemble"]["members"][k] = stats(d.score, d.target)
    t = member_scores(next(iter(out["cnn_ensemble"]["members"])), "cnn", "dev").target
    for name, p in out["members"].items():
        if p["kind"] == "cnn_ensemble":
            p.update(stats(fuse({"cnn_ensemble": out["cnn_ensemble"], "members": {name: {**p, "thr": 0.0, "scale": 1.0}}},
                                "dev"), t, thr=0.0))
        else:
            d = member_scores(name, "lm", "dev")
            p.update(stats(d.score, d.target))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion", default="system/fusion.json")
    ap.add_argument("--set", default="eval", choices=["dev", "eval"])
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    fus = json.loads((ROOT / a.fusion).read_text())
    if a.calibrate:
        (ROOT / "system/fusion_recalibrated.json").write_text(json.dumps(calibrate(fus), indent=1))
        print("wrote system/fusion_recalibrated.json")
        return
    Z = fuse(fus, a.set)
    out = pd.DataFrame({"file_id": Z.index, "Z": Z.values, "label": np.where(Z.values > 0, "real", "fake")})
    (ROOT / "work").mkdir(exist_ok=True)
    out.to_csv(ROOT / f"work/fused_{a.set}.csv", index=False)
    print(len(out), "clips,", out.label.value_counts().to_dict(), f"-> work/fused_{a.set}.csv")


if __name__ == "__main__":
    main()
