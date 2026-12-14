"""Fast BERTScore that reproduces the official Track 2 scorer (bert-score 0.3.13, lang="en", no rescaling).

Official settings resolve to: roberta-large, hidden layer 17, idf off, [CLS]/[SEP] dropped, greedy cosine matching.
We embed every text once, cache the normalised token vectors, and then compute any number of pairs cheaply
(medoids, MBR re-ranking, retrieval), which the official `score()` cannot do without re-embedding each pair.

Check: scripts/check_bscore.py compares against bert_score.score on random pairs (|diff| < 1e-3 expected).
"""
from __future__ import annotations

import re

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "roberta-large"
LAYER = 17


def evidence_text(xml_or_text: str) -> str:
    """What the scorer compares: the text inside <Evidence>, tags removed, whitespace normalised."""
    m = re.search(r"<Evidence>(.*?)</Evidence>", xml_or_text, flags=re.I | re.S)
    body = m.group(1) if m else xml_or_text
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)).strip()


class BScorer:
    def __init__(self, device: str = "cpu", dtype=torch.float32):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModel.from_pretrained(MODEL)
        model.encoder.layer = model.encoder.layer[:LAYER]  # what bert_score does
        self.model = model.to(device=device, dtype=dtype).eval()

    @torch.inference_mode()
    def embed(self, texts: list[str], batch_size: int = 16) -> list[torch.Tensor]:
        """One (n_tokens, 1024) float16 L2-normalised tensor per text, [CLS]/[SEP] removed."""
        out: list[torch.Tensor] = [None] * len(texts)  # type: ignore
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # length-sorted batches
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=510,
                           return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state.float()
            h = torch.nn.functional.normalize(h, dim=-1)
            for j, i in enumerate(idx):
                n = int(enc["attention_mask"][j].sum())
                out[i] = h[j, 1:n - 1].to("cpu", torch.float16)
        return out


def _pad(embs: list[torch.Tensor], device="cpu"):
    L = max(e.shape[0] for e in embs)
    dt = torch.float16 if str(device).startswith("cuda") else torch.float32
    x = torch.zeros(len(embs), L, embs[0].shape[1], dtype=dt)
    m = torch.zeros(len(embs), L, dtype=torch.bool)
    for i, e in enumerate(embs):
        x[i, :e.shape[0]] = e.to(dt)
        m[i, :e.shape[0]] = True
    return x.to(device), m.to(device)


def pairwise_f1(cands: list[torch.Tensor], refs: list[torch.Tensor], block: int = 4, device="cpu",
                ref_chunk: int = 128) -> torch.Tensor:
    """F1 matrix (len(cands), len(refs)) via greedy max-cosine matching, uniform token weights.
    Memory ~ block * ref_chunk * Lc * Lr elements, independent of len(refs)."""
    out = torch.empty(len(cands), len(refs))
    ref_blocks = [_pad(refs[r:r + ref_chunk], device) for r in range(0, len(refs), ref_chunk)]
    for s in range(0, len(cands), block):
        C, cm = _pad(cands[s:s + block], device)         # (nc, Lc, d)
        col = 0
        for R, rm in ref_blocks:                          # (nr, Lr, d)
            sim = torch.einsum("cid,rjd->crij", C, R)     # (nc, nr, Lc, Lr)
            sim.masked_fill_(~rm[None, :, None, :], -2.0)
            p = sim.max(-1).values.float()                # best ref token for each cand token
            p = (p * cm[:, None, :]).sum(-1) / cm.sum(-1)[:, None]
            sim.masked_fill_(~cm[:, None, :, None], -2.0)
            r = sim.max(-2).values.float()                # best cand token for each ref token
            r = (r * rm[None]).sum(-1) / rm.sum(-1)[None]
            out[s:s + block, col:col + R.shape[0]] = (2 * p * r / (p + r)).cpu()
            col += R.shape[0]
            del sim
    return out


def paired_f1(cands: list[torch.Tensor], refs: list[torch.Tensor]) -> torch.Tensor:
    """F1 for aligned pairs cands[i] vs refs[i]."""
    out = torch.empty(len(cands))
    for i, (c, r) in enumerate(zip(cands, refs)):
        sim = c.float() @ r.float().T
        p, rr = sim.max(1).values.mean(), sim.max(0).values.mean()
        out[i] = 2 * p * rr / (p + rr)
    return out
