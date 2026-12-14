# Weights

The model weights are not stored in this repository. They are distributed as one archive,
`TailorTorch-Track2-S36b-weights.zip`; where to obtain it is stated in our system description.
Unzip it in the repository root and check the files:

```bash
cd weights && sha256sum -c SHA256SUMS
```

| File | Member | Size |
|---|---|---|
| `cnn/v59.pt`, `cnn/v62.pt` | LCNN, log-CQT (seeds 0, 1), from scratch | 2.3 MB each |
| `cnn/v60.pt`, `cnn/v68.pt` | ResNet-18, log-CQT (seeds 0, 1), from scratch | 12 MB each |
| `cnn/v61.pt` | LCNN, linear spectrogram, from scratch | 2.8 MB |
| `lm/omni3b_codechard/` | LoRA adapter on Qwen2.5-Omni-3B | 160 MB |
| `lm/omni3b_otts/` | LoRA adapter + upper 16 audio-encoder layers (fp32) on Qwen2.5-Omni-3B | 1.4 GB |
| `lm/omni3b_otts_cc_b1_rc/` | LoRA adapter on Qwen2.5-Omni-3B | 160 MB |
| `lm/gemma3n_otts_cc/` | LoRA adapter on Gemma-3n-E4B-it | 185 MB |

Each `lm/<member>/` holds `adapter_config.json` and `adapter_model.safetensors`.
The base checkpoints are not redistributed; the scripts download them from the Hugging Face Hub at the pinned
revisions (README.md). The adapters can only be used with those checkpoints and under their licences.
