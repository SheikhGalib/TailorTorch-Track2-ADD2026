"""Train one model; every run creates a new experiments/v<N>/ folder.

  python training/train_cnn.py --config configs/cnn/lcnn_cqt.yaml --note v59 [--seed 1]
  P2 (swap) protocol:  --train data/manifests/dev.csv --val data/manifests/train.csv
Resume (default): if an UNFINISHED experiment with the same note and the same resolved config has
checkpoints/resume.pt (written every epoch), training continues there instead of starting a new v<N>. This makes
the supervisor's re-run of a job killed by a lab slot continue where it stopped. --no-resume starts fresh.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less cache bloat when 2 jobs share the GPU
import torch  # noqa: E402
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from add26.data.augment import Augmenter  # noqa: E402
from add26.data.dataset import SR, AudioSource, DynamicChunkSampler, EvalSet, FrameBank, TrainSet  # noqa: E402
from add26.eval.metrics import compute_eer, shortcut_report  # noqa: E402
from add26.models import build_model  # noqa: E402
from add26.train_utils import SAM, bn_recalibrate, make_ema, score_cfg  # noqa: E402
from add26.utils import ROOT, create_experiment, load_config, seed_everything  # noqa: E402


def find_resumable(note, cfg):
    """Latest unfinished experiment with this exact note, an identical resolved config and a resume.pt."""
    want = {k: v for k, v in cfg.items() if not k.startswith("_")}
    for d in sorted((ROOT / "experiments").glob("v*/"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else -1,
                    reverse=True):
        nf, cf = d / "NOTES.md", d / "config.resolved.yaml"
        if (d / "summary.json").exists() or not nf.exists() or not cf.exists():
            continue
        if f"- note: {note}\n" not in nf.read_text() or not (d / "checkpoints" / "resume.pt").exists():
            continue
        have = {k: v for k, v in (yaml.safe_load(cf.read_text()) or {}).items() if not k.startswith("_")}
        if have == want:
            return d
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--note", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--train")
    ap.add_argument("--val")
    ap.add_argument("--epochs", type=int, help="override (e.g. smoke test)")
    ap.add_argument("--limit", type=int, help="use only N train/val files (smoke test)")
    ap.add_argument("--no-resume", action="store_true", help="never continue an unfinished run with the same note")
    ap.add_argument("--init", help="initialise from this checkpoint (fine-tuning); a Linear->cosine head keeps fc weight")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.train:
        cfg["data"]["train"] = a.train
    if a.val:
        cfg["data"]["val"] = a.val
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    exp = None if a.no_resume else find_resumable(a.note, cfg)
    if exp is None:
        exp = create_experiment(a.note, a.config)
        (exp / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("experiment:", exp)

    seed_everything(cfg.get("seed", 0))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d, t = cfg["data"], cfg["train"]
    tr_df = pd.read_csv(ROOT / d["train"])
    va_df = pd.read_csv(ROOT / d["val"])
    if a.limit:
        tr_df, va_df = tr_df.sample(a.limit, random_state=0), va_df.sample(a.limit, random_state=0)
    def _bank(v):
        return [str(ROOT / x) for x in v] if isinstance(v, (list, tuple)) else str(ROOT / v)
    aug = Augmenter({k: (_bank(v) if k.endswith("_bank") else v) for k, v in (cfg.get("aug") or {}).items()})
    os.environ["ADD26_TRIM_EDGES"] = "1" if d.get("trim_edges") else "0"  # same preprocessing in score.py
    os.environ["ADD26_DC_REMOVE"] = "1" if d.get("dc_remove") else "0"
    src = AudioSource(ROOT / "data/cache")
    print("audio banks:", [b.prefix for b in src.banks] or "none (reading wavs from F:)")
    ax = cfg.get("aux")  # D5: {weight: 0.1, features: [...]} regress per-file voice-quality features from the embedding
    aux_arr = None
    if ax:
        vq = pd.concat([pd.read_csv(ROOT / "data/features/vq" / f"{s}.csv") for s in ("train", "dev")]).set_index("file_id")
        A = vq.loc[tr_df.file_id, ax["features"]].astype("float64")
        med, iqr = A.median(), (A.quantile(0.75) - A.quantile(0.25)).replace(0, 1.0)  # stats from the TRAIN split only
        aux_arr = ((A - med) / iqr).clip(-5, 5).to_numpy(np.float32)
        print(f"aux targets: {len(ax['features'])} features, missing {np.isnan(aux_arr).mean():.1%}")
    axf = cfg.get("aux_frame")  # D5b: {weight: 0.1} regress frame-level voiced/F0/F1-F3/HNR tracks from ECAPA frames
    side = cfg.get("side")  # member E: {dim: 6} frame tracks as extra input channels (needs eval.mode full)
    fbank = fnorm = None
    if axf or side:
        fbank = FrameBank([ROOT / "data/features/frames" / s for s in ("train", "dev")])
        Tr = np.concatenate([fbank.get(f) for f in tr_df.file_id])[:, 1:].astype(np.float64)  # TRAIN split stats only
        med = np.nanmedian(Tr, 0)
        iqr = np.nanpercentile(Tr, 75, 0) - np.nanpercentile(Tr, 25, 0)
        fnorm = (med.astype(np.float32), np.where(iqr > 0, iqr, 1.0).astype(np.float32))
        cfg["_frame_norm"] = [fnorm[0].tolist(), fnorm[1].tolist()]  # saved with the checkpoint for scoring
        (exp / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print("frame aux: median", med.round(2), "iqr", iqr.round(2))
    kd = cfg.get("kd")  # member G: {alpha: 0.5, column: soft} teacher P(genuine) column in the TRAIN manifest
    soft_arr = tr_df[kd.get("column", "soft")].to_numpy(np.float32) if kd else None
    tr = TrainSet(tr_df, d.get("crop_sec", 4.0), aug, d.get("loudness_norm", True), source=src, aux=aux_arr, soft=soft_arr,
                  frames=fbank, frame_norm=fnorm)
    if side:
        assert (cfg.get("eval") or {}).get("mode") == "full", "side channels need eval.mode full"
    va = EvalSet(va_df, d.get("loudness_norm", True), source=src, frames=fbank if side else None, frame_norm=fnorm)
    wif = lambda w: seed_everything(cfg.get("seed", 0) * 1000 + w + int(time.time()) % 997)  # noqa: E731
    dyn = d.get("dynamic_chunk")  # {min_sec: 1, max_sec: 6}: per-batch chunk length, no padding
    if dyn:
        bsamp = DynamicChunkSampler(tr_df.duration.values, tr_df.target.values, t["batch_size"], dyn.get("min_sec", 1.0),
                                    dyn.get("max_sec", 6.0), t.get("balanced", True), seed=cfg.get("seed", 0),
                                    dur_bins=dyn.get("dur_bins"))
        dl = DataLoader(tr, batch_sampler=bsamp, num_workers=t.get("num_workers", 6), pin_memory=True,
                        persistent_workers=t.get("num_workers", 6) > 0, worker_init_fn=wif)
    else:
        sampler = tr.balanced_sampler() if t.get("balanced", True) else None
        dl = DataLoader(tr, batch_size=t["batch_size"], sampler=sampler, shuffle=sampler is None,
                        num_workers=t.get("num_workers", 6), drop_last=True, pin_memory=True,
                        persistent_workers=t.get("num_workers", 6) > 0, worker_init_fn=wif)

    model = build_model(cfg).to(dev)
    if a.init:
        st0 = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
        st0 = {k.removeprefix("module."): v for k, v in st0.items() if k != "n_averaged"}
        own = model.state_dict()
        st0 = {k: v for k, v in st0.items() if k in own and own[k].shape == v.shape}
        print("init from", a.init, model.load_state_dict(st0, strict=False))
        with open(exp / "NOTES.md", "a") as f:
            f.write(f"- init: {a.init}\n")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M")
    aux_head = None
    params = list(model.parameters())
    if ax:  # separate head (not in the model state_dict, so scoring code is unchanged)
        model.eval()  # probe embedding size without touching BatchNorm statistics
        with torch.no_grad():
            emb_dim = model(torch.zeros(2, int(d.get("crop_sec", 4.0) * SR), device=dev))[0].shape[1]
        model.train()
        aux_head = torch.nn.Linear(emb_dim, len(ax["features"])).to(dev)
        params += list(aux_head.parameters())
    frame_head = None
    if axf:
        frame_head = torch.nn.Conv1d(model.backbone.frame_dim, 6, 1).to(dev)
        params += list(frame_head.parameters())
    grl = cfg.get("grl")  # 11-29 {weight: 0.1}: channel-adversarial head (gradient reversal) on augmentation domains
    dom_head = None
    if grl:
        tr.domain = True
        model.eval()
        with torch.no_grad():
            emb_dim_g = model(torch.zeros(2, int(d.get("crop_sec", 4.0) * SR), device=dev))[0].shape[1]
        model.train()
        dom_head = torch.nn.Sequential(torch.nn.Linear(emb_dim_g, 64), torch.nn.ReLU(), torch.nn.Linear(64, 5)).to(dev)
        params += list(dom_head.parameters())

        class _GradRev(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.view_as(x)

            @staticmethod
            def backward(ctx, g):
                return -g
    opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[t.get("optimizer", "adam")]
    okw = dict(lr=t["lr"], weight_decay=t.get("wd", 1e-4))
    sam = t.get("sam")
    opt = SAM(params, opt_cls, rho=sam["rho"], adaptive=sam.get("adaptive", False), **okw) if sam \
        else opt_cls(params, **okw)
    base_opt = opt.base_optimizer if sam else opt
    steps = t["epochs"] * len(dl)
    warm = int(t.get("warmup_epochs", 1) * len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        base_opt, lambda s: (s + 1) / max(1, warm) if s < warm else
        t.get("min_lr_ratio", 0.01) + (1 - t.get("min_lr_ratio", 0.01)) * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    ema = make_ema(model, t["ema"]) if t.get("ema") else None
    ls = t.get("label_smoothing", 0.0)
    oc = cfg.get("loss") if (cfg.get("loss") or {}).get("type") == "ocsoftmax" else None  # needs head {type: oc}
    assert not oc or (cfg.get("head") or {}).get("type") == "oc", "loss ocsoftmax needs head: {type: oc}"
    mg = cfg.get("margin")  # {a: 0.06, b: 0.14} with head {type: cosine, scale: 15}
    crop_n = int(d.get("crop_sec", 4.0) * SR)
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")

    def compute_loss(wav, y, aux_t, fr_t=None, soft_t=None, dom_t=None):
        with torch.autocast(**amp):
            if side:  # (B, T, 6) normalised tracks, NaN = unvoiced -> 0
                emb, logits = model(wav, side=torch.nan_to_num(fr_t, nan=0.0).transpose(1, 2))
            else:
                emb, logits = model(wav)
            lg = logits.float()
            if mg:  # duration-scaled additive margin (AASIST2): m = a * chunk_sec + b, on the target-class logit
                m = mg.get("a", 0.06) * wav.shape[1] / SR + mg.get("b", 0.14)
                lg = lg - (cfg["head"].get("scale", 15.0) * m) * F.one_hot(y, 2).float()
            if oc:  # OC-softmax: compact the real class (y=1) around w, push fakes below m_fake
                c = (lg[:, 1] - lg[:, 0]) / cfg["head"].get("scale", 20.0)
                z = torch.where(y == 1, oc.get("m_real", 0.9) - c, c - oc.get("m_fake", 0.2))
                loss = F.softplus(oc.get("alpha", 20.0) * z).mean()
            else:
                loss = F.cross_entropy(lg, y, label_smoothing=ls)
            if soft_t is not None:  # distillation: soft targets [1-p, p] from the (honest, out-of-split) teacher
                tgt = torch.cat([1 - soft_t, soft_t], 1)
                loss = (1 - kd.get("alpha", 0.5)) * loss + kd.get("alpha", 0.5) * F.cross_entropy(lg, tgt)
            if aux_head is not None:
                pred = aux_head(emb.float()).float()
                m = ~torch.isnan(aux_t)
                loss = loss + ax.get("weight", 0.1) * F.smooth_l1_loss(pred[m], aux_t[m])
            if dom_head is not None and dom_t is not None:
                loss = loss + grl.get("weight", 0.1) * F.cross_entropy(dom_head(_GradRev.apply(emb.float())).float(), dom_t)
            if frame_head is not None:
                fp = frame_head(model.backbone.frames.float()).float().transpose(1, 2)  # (B, T, 6)
                assert fp.shape[1] == fr_t.shape[1], (fp.shape, fr_t.shape)
                lv = F.binary_cross_entropy_with_logits(fp[..., 0], fr_t[..., 0])
                m = ~torch.isnan(fr_t[..., 1:])
                lr_ = F.smooth_l1_loss(fp[..., 1:][m], fr_t[..., 1:][m]) if m.any() else fp.sum() * 0
                loss = loss + axf.get("weight", 0.1) * (lv + lr_)
        return loss

    log, best, start = [], (1e9, -1), 1
    rp = exp / "checkpoints" / "resume.pt"
    if rp.exists():
        R = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(R["model"])
        if ema is not None:
            ema.load_state_dict(R["ema"])
        base_opt.load_state_dict(R["opt"])
        sched.load_state_dict(R["sched"])
        for h, k in ((aux_head, "aux_head"), (frame_head, "frame_head")):
            if h is not None:
                h.load_state_dict(R[k])
        log, best, start = R["log"], tuple(R["best"]), R["epoch"] + 1
        random.setstate(R["rng"]["py"]), np.random.set_state(R["rng"]["np"]), torch.set_rng_state(R["rng"]["torch"])
        if dev.type == "cuda" and R["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(R["rng"]["cuda"])
        print(f"RESUMED {exp.name} after epoch {R['epoch']}", flush=True)
        with open(exp / "NOTES.md", "a") as f:
            f.write(f"- resumed after epoch {R['epoch']} ({time.strftime('%Y-%m-%d %H:%M')})\n")
    for ep in range(start, t["epochs"] + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for batch in dl:
            dom_t = None
            if dom_head is not None:
                dom_t, batch = batch[-1].to(dev, non_blocking=True), batch[:-1]
            wav, y = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
            aux_t = batch[2].to(dev, non_blocking=True) if len(batch) > 2 and batch[2].numel() else None
            fr_t = batch[3].to(dev, non_blocking=True) if len(batch) > 3 and batch[3].numel() else None
            soft_t = batch[4].to(dev, non_blocking=True) if len(batch) > 4 else None
            loss = compute_loss(wav, y, aux_t, fr_t, soft_t, dom_t)
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):  # 11-28: one non-finite batch turned R7ch_cqt_dc_ext2 NaN -> skip it
                n_skip = locals().get("n_skip", 0) + 1
                print(f"skip non-finite loss batch (total {n_skip})", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if sam:
                opt.first_step()
                loss2 = compute_loss(wav, y, aux_t, fr_t, soft_t, dom_t)
                opt.zero_grad(set_to_none=True)
                loss2.backward()
                opt.second_step()
            else:
                opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot, nb = tot + loss.item(), nb + 1
        eval_model = ema.module if ema is not None else model
        if t.get("bn_recal"):  # {bn_recal: 50}: re-estimate BN statistics for the weights that are evaluated/saved
            bn_recalibrate(eval_model, dl, dev, int(t["bn_recal"]))
        if ep % t.get("eval_every", 1) == 0 or ep == t["epochs"]:
            sc = score_cfg(eval_model, va, cfg, dev)
            eer, _ = compute_eer(sc.target, sc.score)
            if dev.type == "cuda":
                torch.cuda.empty_cache()  # release eval buffers (GPU is shared by parallel jobs)
        else:
            sc, eer = None, float("nan")
        rec = dict(epoch=ep, loss=tot / max(nb, 1), val_eer=eer, lr=sched.get_last_lr()[0], sec=time.time() - t0)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        state = {"model": eval_model.state_dict(), "cfg": cfg, "epoch": ep}
        torch.save(state, exp / "checkpoints" / "last.pt")
        if sc is not None and eer < best[0]:
            best = (eer, ep)
            if t.get("save_best", True):  # fold runs: last epoch only (no selection on the held-out fold)
                torch.save(state, exp / "checkpoints" / "best.pt")
            sc.merge(va_df[["file_id", "duration", "rms_db"]], on="file_id").to_csv(exp / "scores" / "val_best.csv", index=False)
        if sc is not None and ep == t["epochs"]:
            sc.merge(va_df[["file_id", "duration", "rms_db"]], on="file_id").to_csv(exp / "scores" / "val_last.csv", index=False)
        pd.DataFrame(log).to_csv(exp / "logs" / "train_log.csv", index=False)
        if ep < t["epochs"]:  # full training state for resume after a kill (lab slot); atomic replace
            R = dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None,
                     opt=base_opt.state_dict(), sched=sched.state_dict(), epoch=ep, log=log, best=list(best),
                     aux_head=aux_head.state_dict() if aux_head is not None else None,
                     frame_head=frame_head.state_dict() if frame_head is not None else None,
                     rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                              cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else None))
            torch.save(R, rp.with_suffix(".tmp"))
            os.replace(rp.with_suffix(".tmp"), rp)
    rp.unlink(missing_ok=True)

    last = pd.read_csv(exp / "scores" / "val_last.csv")
    summary = dict(best_eer=best[0], best_epoch=best[1], last_eer=log[-1]["val_eer"], params_M=n_params / 1e6,
                   **shortcut_report(last))
    (exp / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(exp / "NOTES.md", "a") as f:
        f.write(f"- val: {d['val']}\n- last-epoch EER: {summary['last_eer']:.2f}\n"
                f"- best EER: {best[0]:.2f} (epoch {best[1]}; optimistic, selected on val)\n"
                f"- shortcut corr: {json.dumps({k: round(v, 3) for k, v in summary.items() if k.startswith('spearman')})}\n")
    print("summary:", summary)


if __name__ == "__main__":
    main()
