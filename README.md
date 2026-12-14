# TailorTorch: ADD 2026 Track 2 (explainable audio deepfake detection), final system S36b

Code of our final Track 2 submission (Codabench submission 1083569, `S36b`, 78.66 on the official
Track 2 test leaderboard). The system is described in our system description, submitted to the
ADD 2026 organisers.

Team TailorTorch: Sheikh Md. Galib Mahim, Md. Shakhoyat Rahman Shujon, Md. Nayeem
(Khulna University of Engineering & Technology, Khulna, Bangladesh).

## System in one paragraph

Five detectors score every clip on its own: an ensemble of five CNNs trained from scratch on the Track 2 data,
three LoRA-adapted Qwen2.5-Omni-3B models and one LoRA-adapted Gemma-3n-E4B. Each score is normalised with two
statistics frozen on the official dev set, the normalised scores are averaged, and a clip is labelled real if the
average is above zero. The explanation is a fixed text for each predicted class, assembled from training-set
reference explanations to maximise BERTScore.

| Member (paper name) | Model | Weights |
|---|---|---|
| CNN ensemble | 5 CNNs from scratch (`v59`, `v62`, `v60`, `v68`, `v61`) | `weights/cnn/*.pt` |
| `omni3b_codechard` (Omni codec) | Qwen2.5-Omni-3B thinker + LoRA | `weights/lm/omni3b_codechard/` |
| `omni3b_otts` (Omni OTTS+enc) | Qwen2.5-Omni-3B thinker + LoRA, upper audio-encoder half trained | `weights/lm/omni3b_otts/` |
| `omni3b_otts_cc_b1_rc` (Omni mf+rc) | Qwen2.5-Omni-3B thinker + LoRA | `weights/lm/omni3b_otts_cc_b1_rc/` |
| `gemma3n_otts_cc` (Gemma-3n) | Gemma-3n-E4B-it + LoRA | `weights/lm/gemma3n_otts_cc/` |

Public checkpoints (Hugging Face, pinned revisions):

| Checkpoint | Revision | Use |
|---|---|---|
| `Qwen/Qwen2.5-Omni-3B` | `f75b40e3da2003cdd6e1829b1f420ca70797c34e` | base of the three Omni members (thinker only) |
| `google/gemma-3n-E4B-it` | `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10` | base of the Gemma-3n member |
| `roberta-large` | `722cf37b1afa9454edce342e7895e588b6ff1d59` | BERTScore, only to build the explanation texts (training) |

## Run the submitted system

Requirements: Linux, one CUDA GPU with 12 GB (we used an RTX 4070), Python 3.12, `ffmpeg` (training only).

```bash
pip install -r requirements.txt
huggingface-cli login            # Gemma-3n is gated: accept its licence on the Hub first
# unzip the weights archive in this folder (weights/README.md)
bash run_inference.sh /path/to/track2_test_datasets
```

Output: `work/submission/submission.zip`, the Codabench format (a single `prediction.jsonl` at the ZIP root, one
line per clip: `file_id`, `label`, `explanation`). On the official evaluation set this reproduces our submitted file;
`system/reference_submission_S36b.zip` is the file we uploaded (sha256
`38fba9f7d2f1cd13e158f81fb0df9d8f8fa573a69b5c25755f06478e701bf146`).

Steps inside `run_inference.sh`:

1. `scripts/build_manifests.py`: list of evaluation clips (no labels).
2. `scripts/score_cnn.py`: five CNN scores per clip (4 s windows, 50 % hop, mean).
3. `scripts/omni_cls.py`, `scripts/gemma3n_cls.py`: audio-LM score = logit("Real") - logit("Fake") for the prompt
   "Is this speech real or fake? Answer with one word: Real or Fake.", centre 10 s of the clip.
4. `scripts/fuse.py`: z = (score - thr) / scale per member with `thr` and `scale` from the official dev set
   (`system/fusion.json`), mean over members, real iff > 0.
5. `scripts/make_submission.py`: label + class explanation (`system/class_texts.json`) -> ZIP.

Run time on the RTX 4070 for 12,000 clips: CNNs about 30 min in total, each audio-LM member about 1.5 to 2 h.

Each clip is processed on its own. Per-clip pre-processing (edge-silence trim, DC removal, loudness normalisation)
uses only the clip itself. No statistic, threshold or model is fitted on the evaluation data.

## Repository layout

```
run_inference.sh          end-to-end inference (S36b)
scripts/                  inference code (the two LM scripts also train the LM members)
src/add26/                library: audio loading, CNN models and front ends, augmentation
src/add26x/bscore.py      BERTScore re-implementation used to build the explanation texts
system/                   fusion statistics, explanation texts, submitted reference ZIP
weights/                  layout and checksums of the model weights (the weights are not in git)
configs/                  CNN training configs, augmentation configs
training/                 how every weight file and every training set was made (training/README.md)
```

`data/` (manifests, audio caches) and `work/` (scores, outputs) are created by the scripts and are not tracked.
The ADD 2026 data are not included (dataset licence); point the scripts to your copy of the official release.

## Data and rules

Training used only the ADD 2026 Track 2 train and dev partitions, fakes that we generated from them, and non-speech
augmentation corpora (noise, music, room and microphone impulse responses). The evaluation partition was never used
for training or for any statistic. Details: `training/README.md` and the system description.
