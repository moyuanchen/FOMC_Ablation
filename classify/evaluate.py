"""Step 1e: evaluate the LR classifier on held-out turns.

Reads classify/holdout_scored.csv and produces:
  - AUC printed to stdout
  - classify/roc.png            : ROC curve
  - classify/scores_hist.png    : score histogram, colored by Powell vs non-Powell
  - per-speaker mean score table printed to stdout
  - confusion matrix at F1-optimal threshold printed to stdout
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, confusion_matrix

SCORED = Path("classify/holdout_scored.csv")
ROC_PNG = Path("classify/roc.png")
HIST_PNG = Path("classify/scores_hist.png")


def main():
    rows = list(csv.DictReader(SCORED.open()))
    y = np.array([int(r["is_powell"]) for r in rows])
    s = np.array([float(r["score"]) for r in rows])
    speakers = [r["speaker"] for r in rows]
    n_tokens = np.array([int(r["n_tokens"]) for r in rows])

    n_pow = int(y.sum())
    n_oth = len(y) - n_pow
    print(f"loaded {len(y)} turns: {n_pow} Powell, {n_oth} non-Powell\n")

    # --- AUC + ROC ---
    auc = roc_auc_score(y, s)
    fpr, tpr, thr = roc_curve(y, s)
    print(f"AUC: {auc:.4f}")

    # F1-optimal threshold
    f1s = []
    for t in thr:
        pred = (s >= t).astype(int)
        f1s.append(f1_score(y, pred, zero_division=0))
    f1s = np.array(f1s)
    best_i = int(f1s.argmax())
    best_t = thr[best_i]
    best_f1 = f1s[best_i]
    pred = (s >= best_t).astype(int)
    cm = confusion_matrix(y, pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"best F1: {best_f1:.4f} at threshold {best_t:+.4f}")
    print(f"confusion matrix at best F1 (rows=true Powell/not, cols=pred):")
    print(f"           pred=0   pred=1")
    print(f"  true=0   {tn:>6}   {fp:>6}")
    print(f"  true=1   {fn:>6}   {tp:>6}")
    print()

    # --- per-speaker mean ---
    by_spk = defaultdict(list)
    for spk, sc in zip(speakers, s):
        by_spk[spk].append(sc)
    spk_means = sorted(by_spk.items(), key=lambda kv: -np.mean(kv[1]))
    print("per-speaker mean score (descending; high = Powell-like under classifier):")
    print(f"  {'speaker':<28}  {'n':>4}  {'mean(A-B)':>10}")
    print(f"  {'-'*28}  {'-'*4}  {'-'*10}")
    for spk, scs in spk_means:
        print(f"  {spk:<28}  {len(scs):>4}  {np.mean(scs):>+10.4f}")
    print()

    # --- ROC plot ---
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC: likelihood-ratio classifier (Powell vs. not)\non held-out FOMC turns (2020-11-05 + 2020-12-16)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROC_PNG, dpi=140)
    plt.close()
    print(f"wrote {ROC_PNG}")

    # --- Histogram ---
    plt.figure(figsize=(8, 5))
    bins = np.linspace(s.min(), s.max(), 40)
    plt.hist(s[y == 0], bins=bins, alpha=0.6, label=f"non-Powell ({n_oth})", color="steelblue")
    plt.hist(s[y == 1], bins=bins, alpha=0.6, label=f"Powell ({n_pow})", color="crimson")
    plt.axvline(best_t, color="black", linestyle="--", lw=1, label=f"best-F1 threshold ({best_t:+.3f})")
    plt.xlabel("score = mean logp_A − mean logp_B  (per-token log-likelihood ratio)")
    plt.ylabel("turn count")
    plt.title("Score distribution on held-out FOMC turns")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(HIST_PNG, dpi=140)
    plt.close()
    print(f"wrote {HIST_PNG}")


if __name__ == "__main__":
    main()
