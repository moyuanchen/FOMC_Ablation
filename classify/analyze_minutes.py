"""Phase 2 analysis: top-Powell-like chunks + per-meeting mean score over time.

Reads data/minutes_scored.csv and produces:
  - prints top-20 (unfiltered) chunks and top-20 policy-substance chunks
  - classify/meeting_scores.png : per-meeting mean (policy-only) score over time
  - classify/top20_chunks.md    : full text of top-20 policy chunks
  - classify/top20_chunks_unfiltered.md : full text of top-20 unfiltered (mostly rosters)

The attendance roster at the start of each meeting's minutes contains "Jerome
H. Powell, Chair" which Model B never saw (redacted in its training corpus), so
those chunks score artificially high. We filter to the substantive policy
section by skipping everything before the header "Developments in Financial
Markets and Open Market Operations".
"""

from __future__ import annotations

import csv
import datetime as dt
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCORED = ROOT / "data" / "minutes_scored.csv"
MIN_DIR = ROOT / "data" / "minutes"
PLOT = ROOT / "classify" / "meeting_scores.png"
TOP_MD = ROOT / "classify" / "top20_chunks.md"
TOP_RAW_MD = ROOT / "classify" / "top20_chunks_unfiltered.md"
TOP_NONAME_MD = ROOT / "classify" / "top20_chunks_no_name.md"

TRAIN_END = dt.date(2020, 12, 16)
POWELL_START = dt.date(2018, 2, 5)

SECTION_MARKERS = (
    "Developments in Financial Markets and Open Market Operations",
    "Developments in Financial Markets",
    "Staff Review of the Economic Situation",
)

# A chunk is "roster-like" if it contains many of these phrases — they are
# extremely common in attendance lists (which appear at the head of pre-2022
# minutes and the tail of post-2022 minutes) and very rare in policy prose.
ROSTER_PATTERNS = re.compile(
    r"(?:Division of|Reserve Bank of|Office of the|, Board\b|Federal Reserve Bank|"
    r"Senior Associate|Senior Vice|Special Adviser|Principal Economist|Assistant Director|"
    r"Deputy Director|Deputy Manager|General Counsel|Section Chief|Group Manager|"
    r"Special Assistant|Project Manager)"
)
ROSTER_THRESHOLD = 3  # ≥3 matches → roster


def policy_start_offset(text: str) -> int:
    for m in SECTION_MARKERS:
        idx = text.find(m)
        if idx > 0:
            return idx
    return 0


def is_roster_chunk(text: str) -> bool:
    return len(ROSTER_PATTERNS.findall(text)) >= ROSTER_THRESHOLD


def write_top_md(path: Path, top, title: str, note: str):
    md = [f"# {title}\n", note + "\n"]
    for rank, r in enumerate(top, 1):
        md.append(f"## {rank}. {r['meeting_date']}  —  score {r['score']:+.3f}  "
                  f"(logp_A {r['logprob_A']:+.3f}, logp_B {r['logprob_B']:+.3f}, "
                  f"chars {r['char_start']}–{r['char_end']})\n")
        md.append("```\n" + r["text"].strip() + "\n```\n")
    path.write_text("\n".join(md), encoding="utf-8")


def main():
    rows = list(csv.DictReader(SCORED.open()))
    for r in rows:
        r["score"] = float(r["score"])
        r["logprob_A"] = float(r["logprob_A"])
        r["logprob_B"] = float(r["logprob_B"])
        r["char_start"] = int(r["char_start"])
        r["char_end"] = int(r["char_end"])
        r["n_tokens"] = int(r["n_tokens"])
    print(f"loaded {len(rows):,} chunks")

    # Map meeting → policy-section start offset.
    policy_starts: dict[str, int] = {}
    for p in MIN_DIR.glob("minutes_*.txt"):
        ymd = p.stem.replace("minutes_", "")
        date_str = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        text = p.read_text("utf-8")
        policy_starts[date_str] = policy_start_offset(text)

    # tag each chunk
    n_pre = 0
    n_roster = 0
    n_policy = 0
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

    # --- top-20 unfiltered (mostly rosters, kept for reference) ---
    top_raw = sorted(rows, key=lambda r: -r["score"])[:20]
    print()
    print("Top-20 UNFILTERED (note: dominated by attendance rosters):")
    print(f"{'rank':<4} {'meeting':<12} {'score':>7}  preview")
    for rank, r in enumerate(top_raw, 1):
        preview = " ".join(r["text"].split())[:80]
        print(f"  {rank:<2} {r['meeting_date']:<12} {r['score']:+7.3f}  {preview}")
    write_top_md(
        TOP_RAW_MD, top_raw,
        "Top-20 chunks (UNFILTERED)",
        "These are the raw top-20. They are dominated by attendance rosters because "
        "Model B was trained without 'Jerome H. Powell, Chair' (redacted), and the "
        "rosters are dense with proper names that overlap heavily with that redaction."
    )

    # --- top-20 policy-substance only ---
    policy_rows = [r for r in rows if r["is_policy"]]
    top = sorted(policy_rows, key=lambda r: -r["score"])[:20]
    print()
    print("Top-20 POLICY-SUBSTANCE chunks (preamble filtered):")
    print(f"{'rank':<4} {'meeting':<12} {'score':>7}  preview")
    for rank, r in enumerate(top, 1):
        preview = " ".join(r["text"].split())[:80]
        print(f"  {rank:<2} {r['meeting_date']:<12} {r['score']:+7.3f}  {preview}")
    write_top_md(
        TOP_MD, top,
        "Top-20 Powell-like chunks from FOMC minutes — policy substance only",
        "Scored under Model A (full Jan 2018 – Dec 2020 transcripts) vs Model B (same "
        "corpus, Powell turns dropped + Powell name redacted). Score = mean logp_A − "
        "mean logp_B over a 256-token window. Stride = 128. Pre-policy attendance "
        "preamble filtered out (those chunks are dominated by name-redaction artifacts, "
        "see top20_chunks_unfiltered.md)."
    )

    # --- top-20 policy chunks that don't directly name Powell ---
    name_pat = re.compile(r"\b(?:Jerome\s+H\.?\s*Powell|Chair Powell|Chairman Powell|\bPowell\b)")
    no_name = [r for r in policy_rows if not name_pat.search(r["text"])]
    top_noname = sorted(no_name, key=lambda r: -r["score"])[:20]
    print()
    print("Top-20 POLICY chunks that don't directly name Powell (isolates non-name signal):")
    print(f"{'rank':<4} {'meeting':<12} {'score':>7}  preview")
    for rank, r in enumerate(top_noname, 1):
        preview = " ".join(r["text"].split())[:80]
        print(f"  {rank:<2} {r['meeting_date']:<12} {r['score']:+7.3f}  {preview}")
    write_top_md(
        TOP_NONAME_MD, top_noname,
        "Top-20 Powell-like chunks (policy substance, name not mentioned)",
        "Same filter as top20_chunks.md, additionally excluding any chunk that "
        "contains the literal strings 'Powell', 'Jerome H. Powell', 'Chair Powell', "
        "or 'Chairman Powell'. This isolates whatever non-name signal the classifier "
        "is picking up — phrases that Powell tends to use, or topics tightly correlated "
        "with his speech in the training transcripts."
    )

    # --- per-meeting mean over policy chunks ---
    by_meet = defaultdict(list)
    for r in policy_rows:
        by_meet[r["meeting_date"]].append(r["score"])
    meetings = sorted(by_meet)
    dates = [dt.date.fromisoformat(m) for m in meetings]
    means = np.array([np.mean(by_meet[m]) for m in meetings])
    stds = np.array([np.std(by_meet[m]) for m in meetings])
    print()
    print("per-meeting mean score (policy substance only):")
    for d, m, s in zip(dates, means, stds):
        marker = " [TRAIN]" if d <= TRAIN_END else ""
        print(f"  {d.isoformat()}  {m:+.4f}  ± {s:.3f}{marker}")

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
    ax.annotate(f"Powell sworn in\n{POWELL_START}", (POWELL_START, ax.get_ylim()[1]),
                xytext=(8, -2), textcoords="offset points", fontsize=9, va="top")

    ax.set_xlabel("FOMC meeting date")
    ax.set_ylabel("mean LR-classifier score  (logp_A − logp_B)")
    ax.set_title("Mean 'Powell-likeness' across FOMC minutes, 2018-01 → 2026-03\n"
                 "policy-substance chunks only (attendance preamble removed)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator((1, 4, 7, 10)))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(PLOT, dpi=140)
    plt.close(fig)
    print(f"\nwrote {PLOT}")
    print(f"wrote {TOP_MD}")
    print(f"wrote {TOP_RAW_MD}")


if __name__ == "__main__":
    main()
