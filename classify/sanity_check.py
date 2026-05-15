"""Step 1c: spot-check the LR classifier on 5 known-Powell + 5 known-non-Powell turns.

Prints per-turn (logprob_A, logprob_B, score=A-B) so we can eyeball whether Powell
turns reliably score higher than non-Powell turns before running the full sweep.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch

from score import load_model, score_string

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CKPT_A = Path("nanoGPT/out-fomc-full-v2/ckpt.pt")
CKPT_B = Path("nanoGPT/out-fomc-redacted-v2/ckpt.pt")
HOLDOUT = Path("classify/holdout_turns.csv")
N_PER_CLASS = 5
MIN_CHARS = 400  # ignore tiny "Yes." style turns for the spot check


def main():
    print(f"device: {DEVICE}")
    print(f"loading Model A: {CKPT_A}")
    model_a, block_size = load_model(CKPT_A, device=DEVICE)
    print(f"loading Model B: {CKPT_B}")
    model_b, _ = load_model(CKPT_B, device=DEVICE)
    print(f"block_size: {block_size}\n")

    rows = list(csv.DictReader(HOLDOUT.open()))
    powell = [r for r in rows if int(r["is_powell"]) == 1 and int(r["n_chars"]) >= MIN_CHARS]
    other = [r for r in rows if int(r["is_powell"]) == 0 and int(r["n_chars"]) >= MIN_CHARS]
    # sort by length descending, take the longest N — gives more tokens, more reliable signal
    powell.sort(key=lambda r: -int(r["n_chars"]))
    other.sort(key=lambda r: -int(r["n_chars"]))
    sample = [("POWELL", r) for r in powell[:N_PER_CLASS]] + [("OTHER", r) for r in other[:N_PER_CLASS]]

    print(f"{'label':<8} {'speaker':<20} {'meet':<12} {'chars':>6} {'logp_A':>9} {'logp_B':>9} {'A-B':>8}  preview")
    print("-" * 110)
    for label, r in sample:
        lp_a, n_a = score_string(model_a, r["text"], block_size, device=DEVICE)
        lp_b, n_b = score_string(model_b, r["text"], block_size, device=DEVICE)
        preview = r["text"].replace("\n", " ")[:50]
        print(f"{label:<8} {r['speaker']:<20} {r['meeting']:<12} {r['n_chars']:>6} "
              f"{lp_a:>9.4f} {lp_b:>9.4f} {lp_a - lp_b:>+8.4f}  {preview!r}")

    # quick aggregate
    print()
    pow_scores, oth_scores = [], []
    for label, r in sample:
        lp_a, _ = score_string(model_a, r["text"], block_size, device=DEVICE)
        lp_b, _ = score_string(model_b, r["text"], block_size, device=DEVICE)
        (pow_scores if label == "POWELL" else oth_scores).append(lp_a - lp_b)
    # (we recompute above; cheap enough)
    print(f"mean(A-B) on POWELL sample: {sum(pow_scores)/len(pow_scores):+.4f}")
    print(f"mean(A-B) on OTHER  sample: {sum(oth_scores)/len(oth_scores):+.4f}")


if __name__ == "__main__":
    main()
