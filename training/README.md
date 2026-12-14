# How the S36b weights and training sets were made

Everything here is needed only to re-train the system; `run_inference.sh` does not use it. All speech comes from the
ADD 2026 Track 2 train partition (training, fake generation) and dev partition (validation, fusion statistics).
Commands run from the repository root. They are the commands we ran, with paths made relative to this repository.

## 0. Manifests and audio banks

```bash
mkdir -p data && ln -s /path/to/track2_training_datasets data/raw   # labels are read from data/raw/labels/
python scripts/build_manifests.py --train-root data/raw            # data/manifests/{train,dev}.csv
python training/data_gen/cache_audio.py           # optional: int16 banks data/cache/audio_{train,dev} (faster reads)
```

## 1. Augmentation banks (Rule 4, non-speech audio only)

Sources in `$EXTERNAL_DIR` (default `data/external/`): MUSAN (noise and music, no speech subset), OpenSLR-28 room
impulse responses, MIT IR survey, MicIRP microphone impulse responses, MusicNet.

```bash
python training/data_gen/prepare_external.py --only rir
python training/data_gen/prepare_external.py --only noise
python training/data_gen/prepare_external.py --only h2   # MIT IR, MicIRP, MusicNet; every 3rd file held out
```

MUSAN noise files that may contain voice are excluded: by the MUSAN annotations, by title keywords, and by a pitch-based
Praat screen (`training/data_gen/screen_voice.py`; its result is `training/data_gen/lists/musan_noise_voice_flagged.txt`).

## 2. Self-generated fakes (from Track 2 train and dev real clips)

```bash
# DSP re-synthesis: WORLD, Griffin-Lim, mel Griffin-Lim | LPC, WORLD with F0/envelope change, phase vocoder
for s in train dev; do
  python training/data_gen/make_pseudo.py --split $s --workers 10 --name pseudo
  python training/data_gen/make_pseudo.py --split $s --workers 10 --vocoders lpc,worldvc,pv --name pseudo2
done
# own vocoders and codec, trained from random initialisation on Track 2 train real clips (checkpoints: work/vocoders)
python training/data_gen/train_vocoder.py --name hfg   --hours 6 --batch 8 --save-every 10000
python training/data_gen/train_vocoder.py --name vocos --arch vocos --hours 5 --batch 8 --save-every 10000
python training/data_gen/train_vocoder.py --name codec --arch codec --hours 4 --batch 8 --save-every 10000
for s in train dev; do
  python training/data_gen/vocode_neural.py --ckpts hfg/g_020000.pt,hfg/g_final.pt --split $s --name pseudonv
  python training/data_gen/vocode_neural.py --ckpts vocos/g_010000.pt,vocos/g_final.pt --split $s --name pseudovoc
  python training/data_gen/vocode_neural.py --ckpts codec/g_final.pt@1,codec/g_final.pt@2,codec/g_final.pt@4,codec/g_final.pt@8 --split $s --name pseudocodec
  python training/data_gen/vocode_neural.py --ckpts vocos/g_final.pt,hfg/g_final.pt --split $s --name pseudoam --am
done
python training/data_gen/build_r11.py --cap-train 1500 --cap-dev 400   # data/manifests/r6/{train,dev}_pseudo_r11.csv
```

OMNITTS fakes: the Qwen2.5-Omni-3B thinker transcribes a Track 2 train real clip and its talker re-speaks the
transcript in a voice interpolated from the checkpoint's two built-in speaker embeddings (offline only; these modules
are not part of the detector).

```bash
python training/data_gen/omni_tts_gen.py --src data/manifests/r6/train_pseudo_r11.csv --split train --n 900 --seed 0 --out omnitts_train_a
python training/data_gen/omni_tts_gen.py --src data/manifests/r6/train_pseudo_r11.csv --split train --n 900 --seed 7 --out omnitts_train_b
python training/data_gen/build_otts.py    # data/manifests/r6/train_otts.csv = R11 + 1,120 OMNITTS clips x 4
```

## 3. CNN members (from scratch)

```bash
T="--train data/manifests/r6/train_pseudo_r11.csv --val data/manifests/r6/dev_pseudo_r11.csv"
python training/train_cnn.py --config configs/cnn/lcnn_cqt.yaml     $T          --note v59
python training/train_cnn.py --config configs/cnn/lcnn_cqt.yaml     $T --seed 1 --note v62
python training/train_cnn.py --config configs/cnn/resnet18_cqt.yaml $T          --note v60
python training/train_cnn.py --config configs/cnn/resnet18_cqt.yaml $T --seed 1 --note v68
python training/train_cnn.py --config configs/cnn/lcnn_linspec.yaml $T          --note v61
# each run writes experiments/vN/checkpoints/last.pt; copy it to weights/cnn/<member>.pt
```

## 4. Audio-LM members (LoRA; adapters are written to weights/lm/<name>/)

```bash
# Omni codec: two stages
python scripts/omni_cls.py --name omni3b_r11_aug2 --train data/manifests/r6/train_pseudo_r11.csv \
  --epochs 2 --lr 2e-5 --lora-dropout 0.1 --aug configs/aug/far.yaml
python scripts/omni_cls.py --name omni3b_codechard --train data/manifests/r6/train_pseudo_r11.csv \
  --init-adapter weights/lm/omni3b_r11_aug2 --epochs 0.5 --lr 1e-5 --seed 1 --lora-dropout 0.1 --aug configs/aug/codec.yaml

# Omni OTTS+enc: two stages, upper 16 audio-encoder layers trained fully
python scripts/omni_cls.py --name omni3b_enc --train data/manifests/r6/train_pseudo_r11.csv \
  --train-encoder 16 --enc-lr 1e-5 --epochs 2 --lr 2e-5 --bs 2 --accum 8 --seed 9 --lora-dropout 0.1 --aug configs/aug/far.yaml
python scripts/omni_cls.py --name omni3b_otts --train data/manifests/r6/train_otts.csv \
  --init-adapter weights/lm/omni3b_enc --train-encoder 16 --enc-lr 5e-6 --epochs 0.75 --lr 1e-5 --bs 2 --accum 8 \
  --seed 11 --lora-dropout 0.1 --aug configs/aug/far.yaml

# Omni mf+rc: from Omni codec, multi-field loss, random crops
python scripts/omni_cls.py --name omni3b_otts_cc_b1_rc --train data/manifests/r6/train_otts.csv \
  --init-adapter weights/lm/omni3b_codechard --multi-field 0.3 --rand-crop 0.25 --epochs 0.75 --bs 2 --accum 8 \
  --lr 1e-5 --seed 71 --lora-dropout 0.1 --aug configs/aug/codec.yaml

# Gemma-3n
python scripts/gemma3n_cls.py --name gemma3n_otts_cc --train data/manifests/r6/train_otts.csv \
  --epochs 1.25 --lr 1e-4 --bs 2 --accum 8 --seed 79 --lora-dropout 0.1 --rand-crop 0.25 --aug configs/aug/codec.yaml
```

After training, score dev with every member (`--sets dev`, and `python scripts/score_cnn.py --sets dev`) and run
`python scripts/fuse.py --calibrate` to derive the fusion statistics for the new weights.

## 5. Explanation texts (system/class_texts.json)

```bash
python training/explanation/embed_explanations.py --split train   # roberta-large token embeddings of the rationales
python training/explanation/embed_explanations.py --split dev
python training/explanation/coord_text.py --out work/e1b --pool-n 2000 --top-k 150 --pairs 40 --score-n 256 --passes 4
# work/e1b/e1b.json: classes.real.text and classes.fake.text are the two texts in system/class_texts.json
```

## Hardware

All training ran on one NVIDIA RTX 4070 (12 GB). The audio-LMs are loaded in 4-bit NF4 with LoRA.
