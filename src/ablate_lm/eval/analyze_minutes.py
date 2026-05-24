"""Phase-2 analysis: top-scoring chunks + per-meeting mean score over time.

Reads outputs/results/minutes_scored.csv and produces:
  - prints top-20 (unfiltered) chunks and top-20 policy-substance chunks
  - outputs/figures/meeting_scores.png    : per-meeting mean (policy-only) score
  - outputs/results/top20_chunks.md       : full text of top-20 policy chunks
  - outputs/results/top20_chunks_unfiltered.md
  - outputs/results/top20_chunks_no_name.md
"""

from __future__ import annotations

import csv
import datetime as dt
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

from ablate_lm.paths import (
    MINUTES_SCORED, MINUTES_DIR,
    MEETING_SCORES_PNG, TOP_MD, TOP_RAW_MD, TOP_NONAME_MD,
    RESULTS_DIR, FIGURES_DIR,
)

TRAIN_END = dt.date(2020, 12, 16)
POWELL_START = dt.date(2018, 2, 5)

SECTION_MARKERS = (
    "Developments in Financial Markets and Open Market Operations",
    "Developments in Financial Markets",
    "Staff Review of the Economic Situation",
)

ROSTER_PATTERNS = re.compile(
    r"(?:Division of|Reserve Bank of|Office of the|, Board\b|Federal Reserve Bank|"
    r"Senior Associate|Senior Vice|Special Adviser|Principal Economist|Assistant Director|"
    r"Deputy Director|Deputy Manager|General Counsel|Section Chief|Group Manager|"
    r"Special Assistant|Project Manager)"
)
ROSTER_THRESHOLD = 3


def policy_start_offset(text):
    for m in SECTION_MARKERS:
        idx = text.find(m)
        if idx > 0:
            return idx
    return 0


def is_roster_chunk(text):
    return len(ROSTER_PATTERNS.findall(text)) >= ROSTER_THRESHOLD


def write_top_md(path, top, title, note):
    md = [f"# {title}\n", note + "\n"]
    for rank, r in enumerate(top, 1):
        md.append(f"## {rank}. {r['meeting_date']}  —  score {r['score']:+.3f}  "
                  f"(logp_A {r['logprob_A']:+.3f}, logp_B {r['logprob_B']:+.3f}, "
                  f"chars {r['char_start']}–{r['char_end']})\n")
        md.append("```\n" + r["text"].strip() + "\n```\n")
    path.write_text("\n".join(md), encoding="utf-8")


def main():
    rows = list(csv.DictReader(MINUTES_SCORED.open()))
    for r in rows:
        r["score"] = float(r["score"])
        r["logprob_A"] = float(r["logprob_A"])
        r["logprob_B"] = float(r["logprob_B"])
        r["char_start"] = int(r["char_start"])
        r["char_end"] = int(r["char_end"])
        r["n_tokens"] = int(r["n_tokens"])
    print(f"loaded {len(rows):,} chunks")

    policy_starts = {}
    for p in MINUTES_DIR.glob("minutes_*.txt"):
        ymd = p.stem.replace("minutes_", "")
        date_str = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        text = p.read_text("utf-8")
        policy_starts[date_str] = policy_start_offset(text)

    n_pre = n_roster = n_policy = 0
    for r in rows:
        ps = policy_starts.get(r["meeting_date"], 0)
        in_section = r["char_start"] >= ps
        roster_like = is_roster_chunk(r["text"])
        r["is_policy"] = in_section and not roster_like
        if not in_section:
            n_pre += 1
        elif roster_like:
            n_roster += 1
        else:
            n_policy += 1
    print(f"{n_policy:,} policy chunks, {n_roster:,} roster-like (in-section), {n_pre:,} preamble")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    top_raw = sorted(rows, key=lambda r: -r["score"])[:20]
    write_top_md(TOP_RAW_MD, top_raw, "Top-20 chunks (UNFILTERED)",
                 "Raw top-20 — dominated by attendance rosters (Model B was trained "
                 "without 'Jerome H. Powell, Chair' in the redacted corpus).")

    policy_rows = [r for r in rows if r["is_policy"]]
    top = sorted(policy_rows, key=lambda r: -r["score"])[:20]
    write_top_md(TOP_MD, top,
                 "Top-20 target-like chunks from FOMC minutes — policy substance only",
                 "256-token windows, stride 128. Score = mean logp_A − mean logp_B. "
                 "Pre-policy attendance preamble + roster-dense chunks filtered out.")

    name_pat = re.compile(r"\b(?:Jerome\s+H\.?\s*Powell|Chair Powell|Chairman Powell|\bPowell\b)")
    no_name = [r for r in policy_rows if not name_pat.search(r["text"])]
    top_noname = sorted(no_name, key=lambda r: -r["score"])[:20]
    write_top_md(TOP_NONAME_MD, top_noname,
                 "Top-20 target-like chunks (policy substance, name not mentioned)",
                 "Same filter as top20_chunks.md, additionally excluding any chunk "
                 "containing 'Powell' / 'Jerome H. Powell' / 'Chair Powell' / 'Chairman Powell'.")

    by_meet = defaultdict(list)
    for r in policy_rows:
        by_meet[r["meeting_date"]].append(r["score"])
    meetings = sorted(by_meet)
    dates = [dt.date.fromisoformat(m) for m in meetings]
    means = np.array([np.mean(by_meet[m]) for m in meetings])
    stds = np.array([np.std(by_meet[m]) for m in meetings])

    fig, ax = plt.subplots(figsize=(14, 6))
    in_train = np.array([d <= TRAIN_END for d in dates])
    ax.axvspan(POWELL_START, TRAIN_END, color="#fffbcc", alpha=0.65,
               label="Training corpus window\n(Jan 2018 – Dec 2020 transcripts)")
    ax.plot(dates, means, "-", color="gray", lw=1, alpha=0.5, zorder=1)
    ax.fill_between(dates, means - stds, means + stds, color="gray", alpha=0.12,
                    zorder=0, label="±1 SD across chunks within meeting")
    ax.scatter(np.array(dates)[in_train], means[in_train], s=44, color="#c8102e",
               edgecolor="black", lw=0.5, zorder=3, label="In training window")
    ax.scatter(np.array(dates)[~in_train], means[~in_train], s=44, color="#1f6feb",
               edgecolor="black", lw=0.5, zorder=3, label="Post-training (OOD)")
    ax.axhline(0, color="black", lw=0.5, linestyle="--", alpha=0.5)
    ax.axvline(POWELL_START, color="black", lw=1, linestyle=":", alpha=0.8)
    ax.set_xlabel("FOMC meeting date")
    ax.set_ylabel("mean LR-classifier score  (logp_A − logp_B)")
    ax.set_title("Mean target-likeness across FOMC minutes\npolicy-substance chunks only")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(MEETING_SCORES_PNG, dpi=140)
    plt.close(fig)
    print(f"\nwrote {MEETING_SCORES_PNG}")
    print(f"wrote {TOP_MD}")
    print(f"wrote {TOP_RAW_MD}")
    print(f"wrote {TOP_NONAME_MD}")


if __name__ == "__main__":
    main()
