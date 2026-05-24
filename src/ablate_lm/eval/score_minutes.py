"""Chunk every scraped FOMC minutes text and score each chunk under both models.

Window = 256 tokens (= block_size), stride = 128 tokens. For each window we feed
input = tokens[:-1] and target = tokens[1:] to the model and take loss = mean
cross-entropy → mean log-prob = -loss. Both models score the *same* chunks of
the *same* text.

Output: outputs/results/minutes_scored.csv
"""

from __future__ import annotations

import csv
import time

import torch

from ablate_lm.eval.score import load_model, get_enc
from ablate_lm.paths import CKPT_FULL, CKPT_REDACTED, MINUTES_DIR, MINUTES_SCORED, RESULTS_DIR

WINDOW = 256
STRIDE = 128


def char_offsets(enc, text, ids):
    offsets = [0]
    pos = 0
    for t in ids:
        s = enc.decode([t])
        pos += len(s)
        offsets.append(pos)
    if offsets[-1] != len(text):
        offsets[-1] = len(text)
    return offsets


@torch.no_grad()
def score_window(model, ids_tensor):
    x = ids_tensor[:-1].unsqueeze(0)
    y = ids_tensor[1:].unsqueeze(0)
    _, loss = model(x, y)
    return -loss.item(), y.numel()


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    enc = get_enc()
    print(f"device: {device}")
    print(f"loading Model A: {CKPT_FULL}")
    model_a, block_size = load_model(CKPT_FULL, device=device)
    print(f"loading Model B: {CKPT_REDACTED}")
    model_b, _ = load_model(CKPT_REDACTED, device=device)
    assert WINDOW == block_size, f"WINDOW {WINDOW} != block_size {block_size}"

    files = sorted(MINUTES_DIR.glob("minutes_*.txt"))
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
            if end - pos < 32:
                break
            window_ids = torch.tensor(ids[pos:end], dtype=torch.long, device=device)
            lp_a, n_a = score_window(model_a, window_ids)
            lp_b, _ = score_window(model_b, window_ids)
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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with MINUTES_SCORED.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {MINUTES_SCORED} ({len(rows):,} chunks)")


if __name__ == "__main__":
    main()
