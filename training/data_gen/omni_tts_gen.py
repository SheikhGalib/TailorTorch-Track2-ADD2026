"""OMNITTS pseudo-fakes with the public Qwen2.5-Omni-3B checkpoint (offline training-data generation only). No external
speech enters: the input is a REAL ADD 2026 Track 2 clip; the thinker transcribes it and the talker + token2wav re-speak
the same sentence, so every fake is content-matched to a real clip of the same split.

Voice diversity: the checkpoint ships 2 voices (Ethan, Chelsie). Each clip gets a random virtual voice: speaker cond vector =
random mix of the two + Gaussian noise (fixed seeds), ref_mel / talker bos of the nearer base voice. Output 24 kHz ->
16 kHz mono wav in $OMNITTS_DIR (default data/omnitts), plus a manifest in the train-manifest format (label fake, target 0).

  python training/data_gen/omni_tts_gen.py --src data/manifests/r6/train_pseudo_r11.csv --split train --n 900 --seed 0 --out omnitts_train_a
"""
import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("OMNITTS_DIR", ROOT / "data/omnitts"))
SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual "
       "inputs, as well as generating text and speech.")
ASK = "请逐字复述这段语音里说的话，只说原话，不要添加任何其他内容。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-sec", type=float, default=8.0)
    ap.add_argument("--vary", action="store_true", help="12-02: random DiT steps / guidance / sway and talker sampling per clip (artifact diversity)")
    ap.add_argument("--stop-period", action="store_true", help="12-02: end the transcript at the first 。 (7B adds a chatty tail)")
    ap.add_argument("--quant-talker", action="store_true", help="12-02: 4-bit talker too (Omni-7B does not fit 12 GB otherwise)")
    ap.add_argument("--clone-ref", type=float, default=0.0, help="12-02: probability that ref_mel is the log-mel of a real train clip (speaker diversity; voice-clone style)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B", help="12-02: the 7B talker is a second generator of the same approved family")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    from transformers import BitsAndBytesConfig, Qwen2_5OmniForConditionalGeneration
    import librosa
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import omni_cls as oc  # AudioProc: Whisper features + audio-token expansion (avoids the video processor / torchvision)
    from omni_voc import logmel  # 12-02: same log-mel as the Omni BigVGAN/DiT (validated by copy-synthesis)
    src = snapshot_download(a.model)
    proc = oc.AudioProc()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           llm_int8_skip_modules=([] if a.quant_talker else ["talker"]) + ["token2wav", "lm_head", "audio_tower", "talker.codec_head"])
    m = Qwen2_5OmniForConditionalGeneration.from_pretrained(src, quantization_config=q, dtype=torch.bfloat16,
                                                           device_map={"": 0})
    m.thinker.visual = None  # audio only; frees the vision tower
    torch.cuda.empty_cache()
    m.token2wav.float()  # DiT/BigVGAN in fp32 (reference recommends fp32 for token2wav)
    print(f"loaded {a.model}: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    base = {k: v for k, v in m.speaker_map.items()}
    names = sorted(base)

    df = pd.read_csv(ROOT / a.src)
    df = df[(df.label == "real") & (df.split == a.split) & (df.duration >= 1.0) & (df.duration <= a.max_sec)]
    df = df.sample(n=min(a.n, len(df)), random_state=a.seed)
    od = OUT / a.out
    od.mkdir(parents=True, exist_ok=True)
    man = ROOT / f"data/manifests/{a.out}.csv"
    done = set(pd.read_csv(man).src_id) if man.exists() else set()
    rows = pd.read_csv(man).to_dict("records") if man.exists() else []
    rng = random.Random(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    stop = [proc.tokenizer.convert_tokens_to_ids("<|im_end|>")]
    if a.stop_period:
        pid = proc.tokenizer.encode("。", add_special_tokens=False)
        assert len(pid) == 1, pid
        stop.append(pid[0])
    t0 = time.time()
    for i, r in enumerate(df.itertuples()):
        lam = rng.random()
        noise = torch.randn(1, 192, generator=gen) * rng.uniform(0.0, 0.35)
        c = lam * base[names[0]]["cond"].float() + (1 - lam) * base[names[1]]["cond"].float()
        c = c + noise * c.std()
        near = names[0] if lam >= 0.5 else names[1]
        vk = dict(token2wav_num_steps=rng.randint(4, 16), token2wav_guidance_scale=rng.uniform(0.0, 1.0),
                  token2wav_sway_coefficient=rng.uniform(-1.0, 0.0), talker_temperature=rng.uniform(0.7, 1.1),
                  talker_top_p=rng.uniform(0.7, 0.95)) if a.vary else {}
        fid = f"OMNITTS_{a.out}_{i:05d}"
        if r.file_id in done:
            continue
        wav, _ = librosa.load(r.path, sr=16000, mono=True)
        ref = base[near]["ref_mel"]
        if a.clone_ref > 0 and rng.random() < a.clone_ref:
            # ref clip: the source itself (same speaker as the text) or another random real train clip
            rp = r.path if rng.random() < 0.5 else df.path.iloc[rng.randrange(len(df))]
            y16, _ = librosa.load(rp, sr=16000, mono=True)
            y16, _ = librosa.effects.trim(y16, top_db=35)
            mel = logmel(librosa.resample(y16, orig_sr=16000, target_sr=24000)).T[:400]  # (T, 80), natural-log, clamp 1e-5
            ref = torch.from_numpy(mel)[None].to(base[near]["ref_mel"].device, base[near]["ref_mel"].dtype)
            vk_ref = rp
        else:
            vk_ref = ""
        m.speaker_map["v"] = {"bos_token": base[near]["bos_token"], "cond": c, "ref_mel": ref}
        text = (f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n<|audio_bos|>{proc.audio_token}<|audio_eos|>"
                f"{ASK}<|im_end|>\n<|im_start|>assistant\n")
        inp = {k: v.to(m.device) for k, v in proc([text], [wav]).items()}
        inp["input_features"] = inp["input_features"].to(torch.bfloat16)
        with torch.no_grad():
            ids, audio = m.generate(**inp, speaker="v", thinker_max_new_tokens=int(5 * r.duration) + 4, thinker_do_sample=False, thinker_eos_token_id=stop,
                                    talker_max_new_tokens=int(60 * (r.duration + 4)), **vk)
        said = proc.tokenizer.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        if audio is None or audio.numel() < 24000 * 0.8:
            print(f"skip {r.file_id}: no/short audio", flush=True)
            continue
        y = librosa.resample(audio.reshape(-1).float().cpu().numpy(), orig_sr=24000, target_sr=16000)
        y = y / max(1e-6, np.abs(y).max()) * rng.uniform(0.3, 0.9)
        p = od / f"{fid}.wav"
        sf.write(p, y, 16000, subtype="PCM_16")
        rows.append({"file_id": fid, "label": "fake", "target": 0, "path": str(p), "sr": 16000, "channels": 1,
                     "n_samples": len(y), "duration": len(y) / 16000, "rms_db": float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)),
                     "peak": float(np.abs(y).max()), "md5": "", "split": a.split, "src_id": r.file_id, "voice_lam": lam, "ref_src": vk_ref,
                     "text": said, **{k: round(v, 3) for k, v in vk.items()}})
        if len(rows) % 20 == 0:
            pd.DataFrame(rows).to_csv(man, index=False)
            el = time.time() - t0
            print(f"{len(rows)} clips, {el / max(1, i + 1):.1f} s/clip, last: {said[:40]!r} {len(y) / 16000:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(man, index=False)
    print("done", len(rows), man, flush=True)


if __name__ == "__main__":
    main()
