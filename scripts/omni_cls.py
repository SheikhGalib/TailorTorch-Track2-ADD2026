"""Audio-LM real/fake classifier: Qwen2.5-Omni-3B thinker (LLM + its built-in audio encoder) with LoRA on 4-bit
weights. The answer token decides: score = logit("Real") - logit("Fake") at the answer position (higher = more real).

Used for training (S36b members omni3b_codechard, omni3b_otts, omni3b_otts_cc_b1_rc) and for scoring.
gemma3n_cls.py swaps in the Gemma-3n-E4B-it backend and reuses everything else in this file.

Scoring (inference):
  python scripts/omni_cls.py --name omni3b_codechard --score-only --sets eval
      reads   weights/lm/omni3b_codechard/            (LoRA adapter)
      writes  work/lm/omni3b_codechard/scores/eval.csv (file_id, score)
  --sets dev also scores the dev set and writes work/lm/<name>/member_report.json with the dev threshold.

Training: see training/README.md for the exact command of each member.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["ADD26_TRIM_EDGES"] = "1"  # per-clip pre-processing: drop leading/trailing digital silence
os.environ["ADD26_DC_REMOVE"] = "1"   # per-clip pre-processing: remove the DC offset
MODEL = os.environ.get("OMNI_MODEL", "Qwen/Qwen2.5-Omni-3B")
REVISION = os.environ.get("OMNI_REVISION", "f75b40e3da2003cdd6e1829b1f420ca70797c34e")
SYS = "You are an audio forensics expert. You decide whether a speech recording is real human speech or AI-generated."
ASK = "Is this speech real or fake? Answer with one word: Real or Fake."
WEIGHTS = ROOT / "weights/lm"  # one LoRA adapter directory per member
WORK = ROOT / "work/lm"        # scores, reports, training state


class AudioProc:
    """Audio-only Qwen2.5-Omni processor: Whisper features + one <|AUDIO|> token per encoder frame, exactly as
    Qwen2_5OmniProcessor expands it (the stock processor also needs torchvision)."""

    def __init__(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, WhisperFeatureExtractor
        path = MODEL if os.path.isdir(MODEL) else snapshot_download(MODEL, revision=REVISION,
                                                                    allow_patterns=["*.json", "*.txt"])
        self.fe = WhisperFeatureExtractor.from_pretrained(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.audio_token = getattr(self.tokenizer, "audio_token", "<|AUDIO|>")

    def __call__(self, text, audio, sampling_rate=16000, return_tensors="pt", padding=True):
        # pad to the longest clip in the batch; the encoder only reads frames inside feature_attention_mask
        f = self.fe(audio, sampling_rate=sampling_rate, padding="longest", return_attention_mask=True,
                    return_tensors="pt")
        fam = f.pop("attention_mask")
        lens = ((fam.sum(-1) - 1) // 2 + 1 - 2) // 2 + 1
        txt = [s.replace(self.audio_token, "<|audio_placeholder|>" * int(n), 1).replace("<|audio_placeholder|>", self.audio_token)
               for s, n in zip(text, lens)]
        enc = self.tokenizer(txt, return_tensors="pt", padding=True)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "input_features": f["input_features"], "feature_attention_mask": fam}


# Multi-field training target (member omni3b_otts_cc_b1_rc): after the Real/Fake word, the model also predicts the
# fake family (from our own file-id prefixes) and the augmentation channel. Auxiliary losses only; scoring reads Real/Fake.
FAM_WORDS = ["Human", "Unknown", "Talker", "Vocoder", "Signal", "Codec"]
DOM_WORDS = ["Clean", "Compressed", "Noise", "Room", "Equalizer"]  # Augmenter.last_domain 0..4


def family(fid, target):
    if target == 1:
        return 0
    for k, pre in ((2, ("OMNITTS",)), (3, ("PSEUDOAM_", "PSEUDONV_", "PSEUDOVOC_")), (4, ("PSEUDO_", "PSEUDO2_")),
                   (5, ("PSEUDOCODEC_",))):
        if fid.startswith(pre):
            return k
    return 1  # organiser fakes (generator unknown)


def make_processor():
    return AudioProc()


def adapter_dir(name):
    return WEIGHTS / name


def encoder_trained(path):
    """True if the adapter carries fully trained audio-encoder layers (trained with --train-encoder N)."""
    cfg = Path(path) / "adapter_config.json"
    return cfg.exists() and any("audio_tower" in m for m in (json.loads(cfg.read_text()).get("modules_to_save") or []))


def load(a):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig, Qwen2_5OmniThinkerForConditionalGeneration
    ad = adapter_dir(a.name)
    use_saved = (ad / "adapter_config.json").exists() and (a.score_only or a.resume or (WORK / a.name / "train_state.json").exists())
    if use_saved and encoder_trained(ad):
        a.train_encoder = a.train_encoder or 16
    proc = make_processor()
    proc.tokenizer.padding_side = "left"
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True,
                           llm_int8_skip_modules=["lm_head"] + (["audio_tower"] if a.train_encoder else []))
    # only the thinker (LLM + audio encoder) is loaded; the speech-generation modules are never used here
    m = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(MODEL, revision=REVISION, quantization_config=q,
                                                                    torch_dtype=torch.bfloat16, device_map={"": 0})
    if getattr(m, "visual", None) is not None:
        m.visual = None  # audio only
        torch.cuda.empty_cache()
    # memory: only the "Real"/"Fake" rows of lm_head are read, so keep a 2-row head (scores are unchanged)
    tok = proc.tokenizer
    ids_full = [tok.encode(w, add_special_tokens=False)[0] for w in ("Real", "Fake")]
    if getattr(a, "multi_field", 0) > 0 and not a.score_only:  # extra rows for the family / channel answer words
        ids_full = ids_full + [tok.encode(w, add_special_tokens=False)[0] for w in FAM_WORDS + DOM_WORDS]
        assert len(set(ids_full)) == len(ids_full), "multi-field words must map to distinct first tokens"
        m.mf_tok = torch.tensor(ids_full)
    W = m.lm_head.weight.data[ids_full].clone()
    head = torch.nn.Linear(W.shape[1], W.shape[0], bias=False, device=W.device, dtype=W.dtype)
    head.weight.data.copy_(W)
    head.requires_grad_(False)
    m.lm_head = head
    torch.cuda.empty_cache()
    if use_saved:
        # resumed training needs the same k-bit preparation as a fresh run. For scoring, --train-state rebuilds the
        # numerics of the end-of-training model (k-bit preparation keeps norm layers in fp32), the state in which the
        # submitted S36b scores were written (system/fusion.json: score_args)
        if not a.score_only or a.train_state:
            m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
        m = PeftModel.from_pretrained(m, ad, is_trainable=not a.score_only)
    elif a.init_adapter:  # continue from another member's adapter
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
        m = PeftModel.from_pretrained(m, ROOT / a.init_adapter, is_trainable=True)
        m.print_trainable_parameters()
    else:
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
        n_enc = len(m.audio_tower.layers)
        low = n_enc - a.train_encoder
        # --train-encoder N: top N audio layers + ln_post + proj fully trainable (fp32, saved with the adapter);
        # LoRA on the LLM and on the remaining lower audio layers
        enc_kw = dict(modules_to_save=[f"audio_tower.layers.{i}" for i in range(low, n_enc)]
                      + ["audio_tower.ln_post", "audio_tower.proj"]) if a.train_encoder else {}
        enc_pat = (r"audio_tower\.layers\.(" + "|".join(str(i) for i in range(low)) + ")" if low else r"NO_AUDIO_LORA") \
            if a.train_encoder else None
        cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=a.lora_dropout, **enc_kw,
                         target_modules=(r".*(model\.layers\.\d+|" + enc_pat + r")\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|out_proj)|mlp\.(gate_proj|up_proj|down_proj)|fc1|fc2)")
                         if a.train_encoder else
                         r".*(model\.layers|audio_tower\.layers)\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj|out_proj)|mlp\.(gate_proj|up_proj|down_proj)|fc1|fc2)")
        m = get_peft_model(m, cfg)
        m.print_trainable_parameters()
    if a.train_encoder:
        # PEFT keeps the frozen original of every modules_to_save layer next to its trainable copy; the forward only
        # reads the copy, so park the originals on the CPU (fits a 12 GB GPU). Outputs are unchanged.
        from peft.utils import ModulesToSaveWrapper
        for mod in m.modules():
            if isinstance(mod, ModulesToSaveWrapper):
                mod.original_module.to("cpu")
        torch.cuda.empty_cache()
    emb = m.get_input_embeddings()  # frozen; prepare_model_for_kbit_training upcasts it to fp32
    if emb.weight.dtype == torch.float32 and not a.fp32_embeddings:
        emb.to(torch.bfloat16)
    torch.cuda.empty_cache()
    m.enc_autocast = bool(a.train_encoder)
    return proc, m, [0, 1]


def prompt(proc):
    """Qwen2.5-Omni chat format: system text + user audio + user question, then the assistant turn."""
    return (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n<|audio_bos|>{proc.audio_token}<|audio_eos|>"
            f"{ASK}<|im_end|>\n<|im_start|>assistant\n")


class Clips:
    def __init__(self, man, max_sec=8.0, train=False, aug=None):
        from add26.data.dataset import AudioSource, normalize_loudness
        self.df = pd.read_csv(man) if isinstance(man, (str, Path)) else man
        self.src = AudioSource(ROOT / "data/cache")  # packed int16 banks if present, else the wav path
        self.n = int(max_sec * 16000)
        self.train, self.norm = train, normalize_loudness
        self.rand_crop = 0.0
        self.aug = None
        if aug:  # same augmentation for BOTH classes
            import yaml
            from add26.data.augment import Augmenter
            self.aug = Augmenter(yaml.safe_load(open(ROOT / aug))["aug"])

    def __len__(self):
        return len(self.df)

    def get(self, i):
        r = self.df.iloc[i]
        x = self.src(r).astype(np.float32)
        n = self.n
        if self.train and self.rand_crop > 0 and random.random() < self.rand_crop:
            n = min(n, random.randint(24000, max(24000, min(len(x), self.n))))  # label-independent clip length
        if len(x) > n:  # training: random window; scoring: centre window
            s = random.randint(0, len(x) - n) if self.train else (len(x) - n) // 2
            x = x[s:s + n]
        if self.aug is not None and self.train:
            y = self.aug(x)
            if np.all(np.isfinite(y)) and np.sqrt(np.mean(np.square(y, dtype=np.float64))) > 1e-6:
                x = y.astype(np.float32)
            self.last_dom = int(getattr(self.aug, "last_domain", 0))
        return self.norm(x).astype(np.float32), int(r.target), r.file_id


def batch_inputs(proc, text, xs, dev):
    inp = proc(text=[text] * len(xs), audio=xs, sampling_rate=16000, return_tensors="pt", padding=True)
    return {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}


def two_logits(m, inp, ids):
    if getattr(m, "enc_autocast", False):  # fp32 audio layers next to a bf16 LLM
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(**inp, use_cache=False)
    else:
        out = m(**inp, use_cache=False)
    return out.logits[:, -1, ids].float()  # left padding -> last position is the answer slot


@torch.no_grad()
def score(proc, m, ids, ds, text, bs, dev):
    """Each clip is scored on its own (batching only pads; no statistic is shared across clips)."""
    m.eval()
    rows = []
    for s in range(0, len(ds), bs):
        items = [ds.get(i) for i in range(s, min(s + bs, len(ds)))]
        lg = two_logits(m, batch_inputs(proc, text, [x for x, _, _ in items], dev), ids)
        sc = (lg[:, 0] - lg[:, 1]).cpu().numpy()
        rows += [{"file_id": f, "target": t, "score": float(v)} for (_, t, f), v in zip(items, sc)]
        if (s // bs) % 50 == 0:
            print(f"scoring {s}/{len(ds)}", flush=True)
    return pd.DataFrame(rows)


def train(a, proc, m, ids, text, dev):
    ad, out = adapter_dir(a.name), WORK / a.name
    tr = pd.read_csv(ROOT / a.train)
    r, f = tr[tr.target == 1], tr[tr.target == 0]
    n = int(a.epochs * 2 * min(len(r), len(f))) if not a.smoke else a.smoke * a.bs * a.accum
    # class-balanced draws: equal real / fake
    idx = pd.concat([r.sample(n // 2, replace=len(r) < n // 2, random_state=a.seed),
                     f.sample(n // 2, replace=len(f) < n // 2, random_state=a.seed)]).sample(frac=1, random_state=1 + a.seed)
    ds = Clips(idx.reset_index(drop=True), max_sec=a.max_sec, train=True, aug=a.aug or None)
    ds.rand_crop = a.rand_crop
    if a.train_encoder:
        import bitsandbytes as bnb
        lo = [p for nm, p in m.named_parameters() if p.requires_grad and "lora_" in nm]
        en = [p for nm, p in m.named_parameters() if p.requires_grad and "lora_" not in nm]
        assert en and all(p.dtype == torch.float32 for p in en), "encoder copies must be fp32"
        opt = bnb.optim.AdamW8bit([{"params": lo}, {"params": en}], lr=a.lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = len(ds) // (a.bs * a.accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.enc_lr] if a.train_encoder else a.lr,
                                                total_steps=max(steps, 1), pct_start=min(0.3, max(0.05, 2.0 / max(steps, 1))))
    st_f = out / "train_state.json"
    start = json.loads(st_f.read_text())["step"] + 1 if st_f.exists() and (ad / "adapter_config.json").exists() else 0
    for _ in range(start):  # resume: the data order is seeded, so skipping steps gives the same order
        sched.step()
    m.train()
    t0, run = time.time(), []
    for st in range(start, steps):
        for k in range(a.accum):
            j = (st * a.accum + k) * a.bs
            items, doms = [], []
            for i in range(j, j + a.bs):
                items.append(ds.get(i))
                doms.append(getattr(ds, "last_dom", 0))
            inp = batch_inputs(proc, text, [x for x, _, _ in items], dev)
            y = torch.tensor([0 if t == 1 else 1 for _, t, _ in items], device=dev)  # 0 = Real, 1 = Fake
            if a.multi_field > 0:  # teacher-forced [label word][family word] appended after the prompt
                fam = torch.tensor([family(fid, t) for _, t, fid in items], device=dev)
                dom = torch.tensor(doms, device=dev)
                tk = m.mf_tok.to(dev)
                app = torch.stack([tk[y], tk[2 + fam]], 1)
                inp2 = dict(inp, input_ids=torch.cat([inp["input_ids"], app], 1),
                            attention_mask=torch.cat([inp["attention_mask"], torch.ones_like(app)], 1))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=getattr(m, "enc_autocast", False)):
                    L = m(**inp2, use_cache=False).logits[:, -3:, :].float()
                nf = len(FAM_WORDS)
                l_f = torch.nn.functional.cross_entropy(L[:, 1, 2:2 + nf], fam)
                l_d = torch.nn.functional.cross_entropy(L[:, 2, 2 + nf:], dom)
                loss = (torch.nn.functional.cross_entropy(L[:, 0, :2], y) + a.multi_field * (l_f + l_d)) / a.accum
            else:
                loss = torch.nn.functional.cross_entropy(two_logits(m, inp, ids), y) / a.accum
            loss.backward()
            run.append(loss.item() * a.accum)
        torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
        if start and st - start < 20:  # re-warm the optimiser state after a resume
            for g in opt.param_groups:
                g["lr"] *= (st - start + 1) / 20
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if st % 25 == 0 or st == steps - 1:
            print(json.dumps({"step": st, "of": steps, "loss": round(float(np.mean(run[-100:])), 4),
                              "min": round((time.time() - t0) / 60, 1),
                              "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}), flush=True)
        if st and st % 50 == 0 and not a.smoke:
            m.save_pretrained(ad)
            st_f.write_text(json.dumps({"step": st}))
    if a.smoke:
        print("smoke run finished (nothing saved)", flush=True)
        return False
    m.save_pretrained(ad)
    if st_f.exists():
        st_f.unlink()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="member name: adapter in weights/lm/<name>, outputs in work/lm/<name>")
    ap.add_argument("--score-only", action="store_true", help="inference: score --sets with the saved adapter")
    ap.add_argument("--sets", nargs="*", default=["eval"], choices=["dev", "eval"])
    ap.add_argument("--bs", type=int, default=4, help="training batch; scoring uses 2 x bs")
    ap.add_argument("--train-state", action="store_true", help="scoring: rebuild the end-of-training numerics")
    ap.add_argument("--fp32-embeddings", action="store_true", help="keep the input embeddings in fp32 (as before the "
                    "bf16 memory saving was added; omni3b_codechard was scored that way)")
    # training options (training/README.md)
    ap.add_argument("--train", default="data/manifests/r6/train_pseudo_r11.csv")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-sec", type=float, default=6.0)
    ap.add_argument("--rand-crop", type=float, default=0.0, help="share of training clips cut to a random length")
    ap.add_argument("--aug", default="", help="config whose aug: block is applied to training clips (configs/aug/*.yaml)")
    ap.add_argument("--init-adapter", default="", help="start LoRA from this adapter dir (relative to the repo)")
    ap.add_argument("--train-encoder", type=int, default=0, help="fully train the top N audio-encoder layers + projector")
    ap.add_argument("--enc-lr", type=float, default=1e-5)
    ap.add_argument("--multi-field", type=float, default=0.0, help="weight of the family + channel answer losses")
    ap.add_argument("--seed", type=int, default=0, help="training-clip sampling seed")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="train N steps and stop, nothing saved")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    dev = torch.device("cuda")
    out = WORK / a.name
    (out / "scores").mkdir(parents=True, exist_ok=True)
    proc, m, ids = load(a)
    text = prompt(proc)
    if not a.score_only:
        if not train(a, proc, m, ids, text, dev):
            return
    for s in a.sets:
        man = ROOT / f"data/manifests/{s}.csv"
        df = pd.read_csv(man)
        if "target" not in df:
            df["target"] = -1
        sc = score(proc, m, ids, Clips(df, max_sec=10.0), text, 2 * a.bs, dev)
        sc.to_csv(out / "scores" / f"{s}.csv.tmp", index=False)
        os.replace(out / "scores" / f"{s}.csv.tmp", out / "scores" / f"{s}.csv")
        print("scored", s, len(sc), flush=True)
    if (out / "scores/dev.csv").exists():  # dev threshold: midpoint of dev real p1 and dev fake p99
        d = pd.read_csv(out / "scores/dev.csv")
        r_, f_ = d.score[d.target == 1], d.score[d.target == 0]
        thr = float((np.percentile(r_, 1) + np.percentile(f_, 99)) / 2)
        rep = {"member": a.name, "thr": thr, "dev_real_median": float(np.median(r_)),
               "dev_bal_acc": 50 * float((r_ > thr).mean() + (f_ <= thr).mean())}
        (out / "member_report.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
