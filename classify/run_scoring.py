"""Step 1d: score every held-out turn under Model A and Model B.

Writes classify/holdout_scored.csv with columns:
    meeting, speaker, is_powell, n_chars, n_tokens, logprob_A, logprob_B, score, text
where score = logprob_A - logprob_B.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch

from score import load_model, score_string

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CKPT_A = Path("nanoGPT/out-fomc-full-v2/ckpt.pt")
CKPT_B = Path("nanoGPT/out-fomc-redacted-v2/ckpt.pt")
HOLDOUT = Path("classify/holdout_turns.csv")
OUT = Path("classify/holdout_scored.csv")
MIN_CHARS = 0  # score every non-empty turn; small turns will just be noisy


def main():
    print(f"device: {DEVICE}")
    print(f"loading Model A: {CKPT_A}")
    model_a, block_size = load_model(CKPT_A, device=DEVICE)
    print(f"loading Model B: {CKPT_B}")
    model_b, _ = load_model(CKPT_B, device=DEVICE)
    print(f"block_size: {block_size}\n")

    rows = list(csv.DictReader(HOLDOUT.open()))
    rows = [r for r in rows if int(r["n_chars"]) >= MIN_CHARS]
    print(f"scoring {len(rows)} turns ...")

    out_rows = []
    t0 = time.time()
    for i, r in enumerate(rows):
        text = r["text"]
        lp_a, n_a = score_string(model_a, text, block_size, device=DEVICE)
        lp_b, n_b = score_string(model_b, text, block_size, device=DEVICE)
        assert n_a == n_b, (n_a, n_b)
        out_rows.append({
            "meeting": r["meeting"],
            "speaker": r["speaker"],
            "is_powell": int(r["is_powell"]),
            "n_chars": int(r["n_chars"]),
            "n_tokens": n_a,
            "logprob_A": f"{lp_a:.6f}",
            "logprob_B": f"{lp_b:.6f}",
            "score": f"{lp_a - lp_b:.6f}",
            "text": text,
        })
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            dt = time.time() - t0
            print(f"  [{i+1:>3}/{len(rows)}]  {dt:.1f}s elapsed")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {OUT} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
