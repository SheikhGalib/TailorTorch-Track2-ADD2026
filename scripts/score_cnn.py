"""Score clips with the five CNN members (trained from scratch; weights/cnn/<member>.pt).

Each clip is scored on its own: per-clip pre-processing (edge trim, DC removal, loudness normalisation), then
4 s windows with 50 % hop (clips shorter than 4 s are repeat-padded), score = mean over windows of
(logit real - logit fake).

  python scripts/score_cnn.py --sets eval            -> work/cnn/<member>/scores/eval.csv (file_id, score)
  python scripts/score_cnn.py --sets dev eval        -> also dev scores + work/cnn/<member>/member_report.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MEMBERS = ["v59", "v62", "v60", "v68", "v61"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=MEMBERS)
    ap.add_argument("--sets", nargs="*", default=["eval"], choices=["dev", "eval"])
    ap.add_argument("--limit", type=int, default=0, help="score only the first N clips (smoke test)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in a.members:
        st = torch.load(ROOT / f"weights/cnn/{name}.pt", map_location="cpu", weights_only=False)
        cfg = st["cfg"]
        # read at call time by AudioSource: the same per-clip pre-processing as in training
        os.environ["ADD26_TRIM_EDGES"] = str(int(bool(cfg["data"].get("trim_edges", False))))
        os.environ["ADD26_DC_REMOVE"] = str(int(bool(cfg["data"].get("dc_remove", False))))
        from add26.data.dataset import AudioSource, EvalSet
        from add26.models import build_model
        from add26.train_utils import score_cfg
        model = build_model(cfg).to(dev)
        model.load_state_dict({k.removeprefix("module."): v for k, v in st["model"].items() if k != "n_averaged"})
        cfg = dict(cfg, eval={})  # multi-window scoring
        cfg["train"] = dict(cfg["train"], eval_batch=min(cfg["train"].get("eval_batch", 64), 64))
        out = ROOT / "work/cnn" / name
        (out / "scores").mkdir(parents=True, exist_ok=True)
        for s in a.sets:
            df = pd.read_csv(ROOT / f"data/manifests/{s}.csv")
            if a.limit:
                df = df.head(a.limit)
            ds = EvalSet(df, cfg["data"].get("loudness_norm", True), max_sec=160.0, source=AudioSource(ROOT / "data/cache"))
            sc = score_cfg(model, ds, cfg, dev, win_sec=4.0)
            sc[["file_id", "target", "score_mean"]].rename(columns={"score_mean": "score"}).to_csv(out / "scores" / f"{s}.csv", index=False)
            print(name, "scored", s, len(sc), flush=True)
        if (out / "scores/dev.csv").exists():  # dev threshold: midpoint of dev real p1 and dev fake p99
            d = pd.read_csv(out / "scores/dev.csv")
            r, f = d.score[d.target == 1], d.score[d.target == 0]
            thr = float((np.percentile(r, 1) + np.percentile(f, 99)) / 2)
            rep = {"member": name, "thr": thr, "dev_real_median": float(np.median(r)),
                   "dev_bal_acc": 50 * float((r > thr).mean() + (f <= thr).mean())}
            (out / "member_report.json").write_text(json.dumps(rep, indent=1))
            print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
