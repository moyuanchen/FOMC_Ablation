"""Chunk every scraped FOMC minutes text and score each chunk under both models.

Window = 256 tokens (= block_size), stride = 128 tokens. For each window we feed
input = tokens[:-1] and target = tokens[1:] to the model and take loss = mean
cross-entropy → mean log-prob = -loss. Both models score the *same* chunks of
the *same* text.

Output: data/minutes_scored.csv with columns:
    meeting_date, chunk_idx, char_start, char_end, n_tokens,
    logprob_A, logprob_B, score, text
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import torch

from score import load_model, get_enc

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
ROOT = Path(__file__).resolve().parent.parent
CKPT_A = ROOT / "nanoGPT" / "out-fomc-full-v2" / "ckpt.pt"
CKPT_B = ROOT / "nanoGPT" / "out-fomc-redacted-v2" / "ckpt.pt"
MIN_DIR = ROOT / "data" / "minutes"
OUT_CSV = ROOT / "data" / "minutes_scored.csv"
WINDOW = 256
STRIDE = 128


def char_offsets(enc, text: str, ids: list[int]) -> list[int]:
    """Return [offset_of_token_0, offset_of_token_1, ..., offset_after_last] (length len(ids)+1).

    Uses byte-length of each token's UTF-8 decoding. For English FOMC text this
    matches character offsets exactly.
    """
    offsets = [0]
    pos = 0
    for t in ids:
        s = enc.decode([t])
        pos += len(s)
        offsets.append(pos)
    # if there's any mismatch with len(text) it's due to BPE quirks; clamp last
    if offsets[-1] != len(text):
        offsets[-1] = len(text)
    return offsets


@torch.no_grad()
def score_window(model, ids_tensor: torch.Tensor):
    """Return mean log-prob over the (n-1) target positions in this window."""
    x = ids_tensor[:-1].unsqueeze(0)
    y = ids_tensor[1:].unsqueeze(0)
    _, loss = model(x, y)
    return -loss.item(), y.numel()


def main() -> int:
    enc = get_enc()
    print(f"device: {DEVICE}")
    print(f"loading Model A: {CKPT_A}")
    model_a, block_size = load_model(CKPT_A, device=DEVICE)
    print(f"loading Model B: {CKPT_B}")
    model_b, _ = load_model(CKPT_B, device=DEVICE)
    assert WINDOW == block_size, f"WINDOW {WINDOW} != block_size {block_size}"

    files = sorted(MIN_DIR.glob("minutes_*.txt"))
    print(f"{len(files)} meetings to score\n")

    rows = []
    t0 = time.time()
    for fi, p in enumerate(files):
        date_str = p.stem.replace("minutes_", "")
        meeting_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
        text = p.read_text("utf-8")
        ids = enc.encode_ordinary(text)
        T = len(ids)
        if T < 2:
            continue
        offsets = char_offsets(enc, text, ids)

        chunk_idx = 0
        pos = 0
        meeting_rows = []
        while pos < T:
            end = min(pos + WINDOW, T)
            if end - pos < 32:  # skip stubs at tail
                break
            window_ids = torch.tensor(ids[pos:end], dtype=torch.long, device=DEVICE)
            lp_a, n_a = score_window(model_a, window_ids)
            lp_b, n_b = score_window(model_b, window_ids)
            cs, ce = offsets[pos], offsets[end]
            chunk_text = text[cs:ce]
            meeting_rows.append({
                "meeting_date": meeting_date,
                "chunk_idx": chunk_idx,
                "char_start": cs,
                "char_end": ce,
                "n_tokens": n_a,
                "logprob_A": f"{lp_a:.6f}",
                "logprob_B": f"{lp_b:.6f}",
                "score": f"{lp_a - lp_b:.6f}",
                "text": chunk_text,
            })
            chunk_idx += 1
            if end >= T:
                break
            pos += STRIDE
        rows.extend(meeting_rows)
        dt = time.time() - t0
        print(f"  [{fi+1:>2}/{len(files)}] {meeting_date}: {len(meeting_rows)} chunks   ({dt:.1f}s elapsed)")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT_CSV} ({len(rows):,} chunks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
