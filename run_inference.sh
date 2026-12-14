#!/usr/bin/env bash
# TailorTorch, ADD 2026 Track 2: final system S36b, end to end.
#   bash run_inference.sh /path/to/track2_test_datasets
# Output: work/submission/submission.zip (Codabench format: prediction.jsonl at the ZIP root).
# Needs one CUDA GPU with >= 12 GB, the model weights in weights/ (weights/README.md) and Hugging Face access to
# Qwen/Qwen2.5-Omni-3B and google/gemma-3n-E4B-it (gated: accept the licence and run `huggingface-cli login`).
set -euo pipefail
cd "$(dirname "$0")"
EVAL_DIR=${1:?usage: bash run_inference.sh <folder with the evaluation wavs>}
PY=${PYTHON:-python}

$PY scripts/build_manifests.py --eval-dir "$EVAL_DIR"

# 1. five CNNs (trained from scratch)
$PY scripts/score_cnn.py --sets eval

# 2. four audio-LM members; flags as in system/fusion.json (score_args)
$PY -W ignore scripts/omni_cls.py   --name omni3b_codechard     --score-only --sets eval --train-state --fp32-embeddings
$PY -W ignore scripts/omni_cls.py   --name omni3b_otts          --score-only --sets eval --train-state --bs 2
$PY -W ignore scripts/omni_cls.py   --name omni3b_otts_cc_b1_rc --score-only --sets eval --train-state --bs 2
$PY -W ignore scripts/gemma3n_cls.py --name gemma3n_otts_cc     --score-only --sets eval --bs 2

# 3. fusion with frozen dev statistics, label, explanation, ZIP
$PY scripts/fuse.py --set eval
$PY scripts/make_submission.py
sha256sum work/submission/submission.zip system/reference_submission_S36b.zip || true
