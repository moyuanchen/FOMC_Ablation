"""Score every held-out turn under Model A and Model B.

Writes outputs/results/holdout_scored.csv with columns:
    meeting, speaker, is_powell, n_chars, n_tokens, logprob_A, logprob_B, score, text
where score = logprob_A - logprob_B.
"""

from __future__ import annotations

import csv
import time

import torch

from ablate_lm.eval.score import load_model, score_string
from ablate_lm.paths import CKPT_FULL, CKPT_REDACTED, HOLDOUT_TURNS, HOLDOUT_SCORED, RESULTS_DIR

MIN_CHARS = 0


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}")
    print(f"loading Model A: {CKPT_FULL}")
    model_a, block_size = load_model(CKPT_FULL, device=device)
    print(f"loading Model B: {CKPT_REDACTED}")
    model_b, _ = load_model(CKPT_REDACTED, device=device)
    print(f"block_size: {block_size}\n")

    rows = list(csv.DictReader(HOLDOUT_TURNS.open()))
    rows = [r for r in rows if int(r["n_chars"]) >= MIN_CHARS]
    print(f"scoring {len(rows)} turns ...")

    out_rows = []
    t0 = time.time()
    for i, r in enumerate(rows):
        text = r["text"]
        lp_a, n_a = score_string(model_a, text, block_size, device=device)
        lp_b, n_b = score_string(model_b, text, block_size, device=device)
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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with HOLDOUT_SCORED.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {HOLDOUT_SCORED} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
