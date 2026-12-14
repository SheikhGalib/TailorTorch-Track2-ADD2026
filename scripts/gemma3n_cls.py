"""Gemma-3n-E4B-it (public multimodal LM checkpoint with a built-in audio encoder) as a real/fake classifier.
Same data, prompt question, training loop, scoring and outputs as omni_cls.py; only the model backend differs.
S36b member: gemma3n_otts_cc.

Memory plan (12 GB GPU): LLM linears 4-bit NF4; audio tower bf16 (never 4-bit) with LoRA; vision tower dropped;
the per-layer embedding table stays on the CPU (row gather per step); lm_head cut to the 2 answer rows.

  python scripts/gemma3n_cls.py --name gemma3n_otts_cc --score-only --sets eval
The checkpoint is gated on the Hugging Face Hub: accept the Gemma terms and log in (huggingface-cli login) first.
"""
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omni_cls as oc  # noqa: E402

GEMMA = os.environ.get("GEMMA_MODEL", "google/gemma-3n-E4B-it")
GEMMA_REVISION = os.environ.get("GEMMA_REVISION", "c1221e9c62e34a43ab7ffacd1be0ea71f126ef10")


def src():
    if os.path.isdir(GEMMA):
        return GEMMA
    from huggingface_hub import snapshot_download
    return snapshot_download(GEMMA, revision=GEMMA_REVISION)


class Proc:
    def __init__(self):
        from transformers import AutoProcessor
        self.p = AutoProcessor.from_pretrained(src())
        self.tokenizer = self.p.tokenizer
        self.tokenizer.padding_side = "left"
        self.audio_token = self.p.audio_token

    def __call__(self, text, audio, sampling_rate=16000, return_tensors="pt", padding=True):
        d = self.p(text=text, audio=list(audio), sampling_rate=sampling_rate, return_tensors=return_tensors, padding=padding)
        return dict(d)


def prompt(proc):
    return f"<start_of_turn>user\n{oc.SYS}\n{proc.audio_token}\n{oc.ASK}<end_of_turn>\n<start_of_turn>model\n"


def _cpu_embedding(emb, dev):
    """Keep a (huge) embedding table on the CPU: gather rows there, ship only the rows to the GPU."""
    emb.to("cpu")
    fwd = emb.forward
    emb.forward = lambda ids: fwd(ids.to("cpu")).to(dev)


def load(a):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import BitsAndBytesConfig, Gemma3nForConditionalGeneration
    assert not a.train_encoder, "Gemma-3n: the audio tower is trained with LoRA; --train-encoder is not supported"
    assert not a.multi_field, "Gemma-3n: --multi-field is not supported"
    proc = Proc()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           bnb_4bit_use_double_quant=True,
                           llm_int8_skip_modules=["lm_head", "audio_tower", "embed_audio", "vision_tower", "embed_vision", "altup"])
    m = Gemma3nForConditionalGeneration.from_pretrained(src(), quantization_config=q, dtype=torch.bfloat16, device_map={"": 0})
    m.model.vision_tower = None  # audio only
    # the 30.0 final-logit softcap saturates the 2-logit readout and kills the gradient: no softcap here
    m.config.get_text_config().final_logit_softcapping = None
    lm = m.model.language_model
    _cpu_embedding(lm.embed_tokens_per_layer, torch.device("cuda", 0))
    tok = proc.tokenizer
    ids_full = [tok.encode(w, add_special_tokens=False) for w in ("Real", "Fake")]
    assert all(len(x) == 1 for x in ids_full), ids_full
    W = lm.embed_tokens.weight.data[[x[0] for x in ids_full]].clone()
    head = torch.nn.Linear(W.shape[1], 2, bias=False, device=W.device, dtype=W.dtype)
    head.weight.data.copy_(W)
    head.requires_grad_(False)
    m.lm_head = head
    m.config.tie_word_embeddings = False
    m.config.text_config.tie_word_embeddings = False
    m._tied_weights_keys = []
    torch.cuda.empty_cache()
    # no prepare_model_for_kbit_training: it would upcast the bf16 audio tower and embeddings to fp32 (+4 GB)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    ad = oc.adapter_dir(a.name)
    if (ad / "adapter_config.json").exists() and (a.score_only or a.resume or (oc.WORK / a.name / "train_state.json").exists()):
        m = PeftModel.from_pretrained(m, ad, is_trainable=not a.score_only)
    elif a.init_adapter:
        m = PeftModel.from_pretrained(m, oc.ROOT / a.init_adapter, is_trainable=True)
        m.print_trainable_parameters()
    else:
        pat = (r".*(language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
               r"|audio_tower\.conformer\.\d+\.(attention\.attn\.(q_proj|k_proj|v_proj)|attention\.post"
               r"|ffw_layer_(start|end)\.ffw_layer_[12]|lconv1d\.linear_(start|end))"
               r"|embed_audio\.embedding_projection)")
        hit = [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and re.fullmatch(pat, n)]
        assert sum("audio_tower" in n for n in hit) >= 12 * 9, "audio tower not matched"
        m = get_peft_model(m, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=a.lora_dropout, target_modules=pat))
        m.print_trainable_parameters()
    torch.cuda.empty_cache()
    m.enc_autocast = True  # bf16 autocast (audio tower bf16, LoRA parameters fp32)
    return proc, m, [0, 1]


oc.load, oc.prompt, oc.make_processor = load, prompt, Proc
if __name__ == "__main__":
    oc.main()
