"""Cache BERTScore token embeddings (roberta-large L17, normalised, fp16) of reference Evidence texts on the SSD.

  python training/explanation/embed_explanations.py --split train      # -> data/cache/expl_train.{npy,csv}
Bank layout as audio banks: one (total_tokens, 1024) fp16 .npy + index CSV (file_id, label, offset, length).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from add26x.bscore import BScorer, evidence_text  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--gpu-frac", type=float, default=0.16)
a = ap.parse_args()
if a.device.startswith("cuda"):
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
rows = [json.loads(l) for l in open(ROOT / f"data/raw/labels/{a.split}_labels.jsonl")]
bs = BScorer(a.device, torch.float16 if a.device.startswith("cuda") else torch.float32)
lens, offs, chunks, off = [], [], [], 0
for s in range(0, len(rows), 512):
    E = bs.embed([evidence_text(r["explanation"]) for r in rows[s:s + 512]])
    for e in E:
        lens.append(e.shape[0]); offs.append(off); off += e.shape[0]
        chunks.append(e.numpy())
    print(s + len(E), "/", len(rows), flush=True)
out = ROOT / "data/cache" / f"expl_{a.split}"
arr = np.concatenate(chunks).astype(np.float16, copy=False)  # one copy only (peak RAM ~2x array, was ~3x)
del chunks
np.save(f"{out}.npy", arr)
pd.DataFrame({"file_id": [r["file_id"] for r in rows], "label": [r["label"] for r in rows],
              "offset": offs, "length": lens}).to_csv(f"{out}.csv", index=False)
print("tokens", off, "->", out)
