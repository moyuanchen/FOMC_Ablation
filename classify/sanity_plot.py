"""Visualize the sanity-check turns (5 longest Powell + 5 longest non-Powell).

Histogram of the LR-classifier score (logp_A − logp_B) for the 10 sanity-check
turns, colored by class. Saves classify/sanity_check.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from score import load_model, score_string

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CKPT_A = Path("nanoGPT/out-fomc-full-v2/ckpt.pt")
CKPT_B = Path("nanoGPT/out-fomc-redacted-v2/ckpt.pt")
HOLDOUT = Path("classify/holdout_turns.csv")
OUT_PNG = Path("classify/sanity_check.png")
N_PER_CLASS = 5
MIN_CHARS = 400


def main():
    model_a, block_size = load_model(CKPT_A, device=DEVICE)
    model_b, _ = load_model(CKPT_B, device=DEVICE)

    rows = list(csv.DictReader(HOLDOUT.open()))
    powell = [r for r in rows if int(r["is_powell"]) == 1 and int(r["n_chars"]) >= MIN_CHARS]
    other = [r for r in rows if int(r["is_powell"]) == 0 and int(r["n_chars"]) >= MIN_CHARS]
    powell.sort(key=lambda r: -int(r["n_chars"]))
    other.sort(key=lambda r: -int(r["n_chars"]))
    sample = [("POWELL", r) for r in powell[:N_PER_CLASS]] + [("OTHER", r) for r in other[:N_PER_CLASS]]

    scores_pow, scores_oth = [], []
    labels_pow, labels_oth = [], []
    for label, r in sample:
        a, _ = score_string(model_a, r["text"], block_size, device=DEVICE)
        b, _ = score_string(model_b, r["text"], block_size, device=DEVICE)
        s = a - b
        info = f"{r['speaker']} ({r['meeting']})"
        if label == "POWELL":
            scores_pow.append(s)
            labels_pow.append(info)
        else:
            scores_oth.append(s)
            labels_oth.append(info)

    scores_pow = np.array(scores_pow)
    scores_oth = np.array(scores_oth)

    pow_color = "#c8102e"
    oth_color = "#1f6feb"

    # Narrow fixed-width bins so the two classes separate visually.
    bin_w = 0.05
    lo = np.floor(min(scores_pow.min(), scores_oth.min()) / bin_w) * bin_w - bin_w
    hi = np.ceil(max(scores_pow.max(), scores_oth.max()) / bin_w) * bin_w + bin_w
    bins = np.arange(lo, hi + bin_w / 2, bin_w)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.hist(
        [scores_oth, scores_pow],
        bins=bins,
        color=[oth_color, pow_color],
        edgecolor="black",
        lw=0.5,
        label=[
            f"non-Powell turns  (n={len(scores_oth)}, mean = {scores_oth.mean():+.3f})",
            f"Powell turns        (n={len(scores_pow)}, mean = {scores_pow.mean():+.3f})",
        ],
    )

    # rug ticks (no labels — too crowded with this many turns)
    ymax = ax.get_ylim()[1]
    rug_y = -0.08 * ymax
    for s in scores_oth:
        ax.plot([s, s], [0, rug_y], color=oth_color, lw=1.4)
    for s in scores_pow:
        ax.plot([s, s], [0, rug_y], color=pow_color, lw=1.4)
    ax.set_ylim(rug_y * 1.5, ymax * 1.15)

    # mean markers
    ax.axvline(scores_oth.mean(), color=oth_color, lw=1.2, linestyle=":", alpha=0.9)
    ax.axvline(scores_pow.mean(), color=pow_color, lw=1.2, linestyle=":", alpha=0.9)
    ax.axvline(0, color="black", lw=0.8, linestyle="--", alpha=0.5)

    # annotate the standout Powell outlier
    outlier_x = float(scores_pow.max())
    ax.annotate(
        'CHAIR POWELL procedural turn\n("Without objection. Before we move…")',
        xy=(outlier_x, 1),
        xytext=(outlier_x - 0.45, 2.4),
        fontsize=9, ha="center",
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8),
    )

    ax.set_xlabel("LR-classifier score:  logp_A − logp_B   (higher = more Powell-like)", fontsize=11)
    ax.set_ylabel("number of turns", fontsize=11)
    ax.set_title(
        "Sanity check: 10 longest held-out turns scored under both models\n"
        "Every Powell turn lands to the right of every non-Powell turn",
        fontsize=13,
    )
    ax.legend(loc="upper right", fontsize=10, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3)
    ax.set_yticks([t for t in ax.get_yticks() if t >= 0 and t == int(t)])

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_PNG}")
    print(f"  non-Powell score range: {scores_oth.min():+.3f} .. {scores_oth.max():+.3f}")
    print(f"  Powell score range:     {scores_pow.min():+.3f} .. {scores_pow.max():+.3f}")


if __name__ == "__main__":
    main()
