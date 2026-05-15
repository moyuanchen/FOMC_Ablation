"""Likelihood scoring utilities for the two trained nanoGPT checkpoints.

Loads a checkpoint via nanoGPT's GPTConfig/GPT, and scores arbitrary text via
mean per-token log-probability under sliding windows of length block_size with
stride block_size // 2.

Conventions:
- score_text(model, ids, block_size) -> (mean_logprob_per_token, n_tokens_scored)
- per-token log-prob computed via log_softmax over the model's own logits
  (we ignore the loss the model returns and compute it ourselves so we can
   skip overlap regions cleanly).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import tiktoken

# allow `from model import GPT, GPTConfig`
NANOGPT_DIR = Path(__file__).resolve().parent.parent / "nanoGPT"
if str(NANOGPT_DIR) not in sys.path:
    sys.path.insert(0, str(NANOGPT_DIR))

from model import GPT, GPTConfig  # noqa: E402

_ENC = None


def get_enc():
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("gpt2")
    return _ENC


def load_model(ckpt_path: str | os.PathLike, device: str = "mps"):
    """Load a nanoGPT model from a checkpoint; returns (model, block_size)."""
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    gptconf = GPTConfig(**ckpt["model_args"])
    model = GPT(gptconf)
    sd = ckpt["model"]
    prefix = "_orig_mod."
    for k in list(sd.keys()):
        if k.startswith(prefix):
            sd[k[len(prefix):]] = sd.pop(k)
    model.load_state_dict(sd)
    model.eval()
    model.to(device)
    return model, gptconf.block_size


@torch.no_grad()
def score_text(model, ids: torch.Tensor, block_size: int, device: str = "mps", stride: int | None = None):
    """Mean per-token log-probability under the model.

    ids: 1-D LongTensor of token ids (length T).
    Returns: (mean_logp_per_token, n_tokens_scored).
    Uses overlapping windows of size block_size with stride block_size//2 and
    only counts each target position once.
    """
    if stride is None:
        stride = block_size // 2
    ids = ids.to(device)
    T = ids.size(0)
    if T < 2:
        return float("nan"), 0

    # If short enough, one shot.
    if T <= block_size:
        x = ids[:-1].unsqueeze(0)
        y = ids[1:].unsqueeze(0)
        logits, _ = model(x, y)
        logp = F.log_softmax(logits.float(), dim=-1)
        per = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1).squeeze(0)
        return per.mean().item(), per.numel()

    total_lp = 0.0
    n_scored = 0
    next_global_target = 1  # next target index we still need to score
    pos = 0
    while True:
        end = min(pos + block_size, T)
        seq = ids[pos:end]
        if seq.size(0) < 2:
            break
        x = seq[:-1].unsqueeze(0)
        y = seq[1:].unsqueeze(0)
        logits, _ = model(x, y)
        logp = F.log_softmax(logits.float(), dim=-1)
        per = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1).squeeze(0)
        first_global_target = pos + 1
        skip = max(0, next_global_target - first_global_target)
        if skip < per.size(0):
            chunk = per[skip:]
            total_lp += chunk.sum().item()
            n_scored += chunk.size(0)
            next_global_target = first_global_target + per.size(0)
        if end >= T:
            break
        pos += stride
    return total_lp / max(1, n_scored), n_scored


def score_string(model, text: str, block_size: int, device: str = "mps"):
    enc = get_enc()
    ids = torch.tensor(enc.encode_ordinary(text), dtype=torch.long)
    return score_text(model, ids, block_size, device=device)
