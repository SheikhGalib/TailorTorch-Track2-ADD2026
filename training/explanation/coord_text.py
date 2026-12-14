"""E1b: BERTScore-optimal class text by coordinate ascent over whole sections.

Each of the five rationale sections is swapped as a whole:
  cand[s] = top-K section texts of class c by in-pool centrality (mean F1 vs the other section texts, pool split A)
            + the K2 best pairs "t1 t2" of them (lets length grow), from verbatim training sections
  x0      = stitched section medoid (E0b); then repeat passes over sections: try every cand[s] in slot s, scored by
            exact official BERTScore-F1 of the whole text vs S (score_n train refs, split B), keep the best.
  pick    = the pass iterate with the best dev-A F1 (true dev labels); report dev-B.

  python training/explanation/coord_text.py --out work/e1b --pool-n 2000 --top-k 150 --pairs 40
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from add26x.bscore import BScorer, pairwise_f1  # noqa: E402

SECTIONS = ["Spectral", "Prosody", "Pronunciation", "Noise", "OtherAnomalies"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="experiments/v8")
ap.add_argument("--device", default="cuda")
ap.add_argument("--gpu-frac", type=float, default=0.25)
ap.add_argument("--pool-n", type=int, default=600)
ap.add_argument("--score-n", type=int, default=256)
ap.add_argument("--top-k", type=int, default=60, help="single section texts per slot")
ap.add_argument("--pairs", type=int, default=20, help="concatenated pairs per slot (from the top 8 singles)")
ap.add_argument("--passes", type=int, default=4)
ap.add_argument("--classes", nargs="*", default=["real", "fake"])
a = ap.parse_args()
dev = a.device
if dev.startswith("cuda"):
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)


def load_cache(split):
    return pd.read_csv(ROOT / f"data/cache/expl_{split}.csv"), np.load(ROOT / f"data/cache/expl_{split}.npy", mmap_mode="r")


def ref_embs(meta, arr, idx):
    return [torch.from_numpy(np.array(arr[o:o + n])) for o, n in zip(meta.offset.values[idx], meta.length.values[idx])]


def section(xml, s):
    m = re.search(f"<{s}>(.*?)</{s}>", xml, re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


rows = {r["file_id"]: r for r in map(json.loads, open(ROOT / "data/raw/labels/train_labels.jsonl"))}
tmeta, tarr = load_cache("train")
dmeta, darr = load_cache("dev")
bs = BScorer(dev, torch.float16 if dev.startswith("cuda") else torch.float32)


def mean_f1(texts, refs):
    return pairwise_f1(bs.embed(texts, batch_size=16), refs, device=dev, block=2, ref_chunk=64).mean(1)


res = {"args": vars(a), "classes": {}}
for c in a.classes:
    t0 = time.time()
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(tmeta.label.values == c)
    rng.shuffle(idx)
    pool_idx, score_idx = idx[:a.pool_n], idx[a.pool_n:a.pool_n + a.score_n]
    S = ref_embs(tmeta, tarr, score_idx)
    didx = np.flatnonzero(dmeta.label.values == c)
    rng.shuffle(didx)
    dA, dB = ref_embs(dmeta, darr, didx[: len(didx) // 2]), ref_embs(dmeta, darr, didx[len(didx) // 2:])

    cands = []
    for s in SECTIONS:
        texts = list(dict.fromkeys(t for t in (section(rows[f]["explanation"], s) for f in tmeta.file_id.values[pool_idx]) if t))
        e = bs.embed(texts, batch_size=64)
        M = pairwise_f1(e, e, device=dev, block=8)
        M.fill_diagonal_(float("nan"))
        cen = torch.nanmean(M, 1)
        top = [texts[i] for i in torch.argsort(cen, descending=True)[: a.top_k].tolist()]
        best8 = top[:8]
        pairs = [f"{x} {y}" for i, x in enumerate(best8) for y in best8[i + 1:]][: a.pairs]
        cands.append(top + pairs)
        print(f"[{c}] {s}: {len(texts)} unique, top centrality {float(cen.max()):.4f}", flush=True)

    x = [cd[0] for cd in cands]  # start = per-section medoid (rank 1 by centrality) = E0b on this pool
    cur = float(mean_f1([" ".join(x)], S)[0])
    traj = [{"pass": 0, "slot": None, "words": len(" ".join(x).split()), "S": cur, "text": " ".join(x)}]
    print(f"[{c}] start S {cur:.5f} words {traj[0]['words']}", flush=True)
    for p in range(1, a.passes + 1):
        changed = False
        for k in range(len(SECTIONS)):
            ys = [x[:k] + [t] + x[k + 1:] for t in cands[k]]
            f = mean_f1([" ".join(y) for y in ys], S)
            b = int(f.argmax())
            if float(f[b]) > cur + 1e-5 and ys[b] != x:
                x, cur, changed = ys[b], float(f[b]), True
            traj.append({"pass": p, "slot": SECTIONS[k], "words": len(" ".join(x).split()), "S": cur, "text": " ".join(x)})
            print(f"[{c}] pass {p} {SECTIONS[k]:14s} S {cur:.5f} words {traj[-1]['words']} ({time.time() - t0:.0f}s)", flush=True)
        if not changed:
            break

    texts = list(dict.fromkeys(t["text"] for t in traj))
    fa, fb = mean_f1(texts, dA), mean_f1(texts, dB)
    b = int(fa.argmax())
    res["classes"][c] = {"text": texts[b], "words": len(texts[b].split()), "devA": float(fa[b]), "devB": float(fb[b]),
                         "start_devA": float(fa[0]), "start_devB": float(fb[0]),
                         "iterates": [{"words": len(t.split()), "devA": float(u), "devB": float(v)} for t, u, v in zip(texts, fa, fb)],
                         "trajectory": traj}
    print(f"[{c}] pick: words {len(texts[b].split())} devA {fa[b]:.5f} (start {fa[0]:.5f}) devB {fb[b]:.5f} (start {fb[0]:.5f})", flush=True)
    json.dump(res, open(out / "e1b.json", "w"), indent=1, ensure_ascii=False)

if len(res["classes"]) == 2:
    r = res["classes"]
    res["E1b_devB_balanced"] = 50 * (r["real"]["devB"] + r["fake"]["devB"])
    res["start_devB_balanced"] = 50 * (r["real"]["start_devB"] + r["fake"]["start_devB"])
    print(f"dev-B balanced (true dev labels): E1b {res['E1b_devB_balanced']:.2f} vs start {res['start_devB_balanced']:.2f}")
json.dump(res, open(out / "e1b.json", "w"), indent=1, ensure_ascii=False)
