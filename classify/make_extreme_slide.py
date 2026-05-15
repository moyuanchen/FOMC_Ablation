"""One-slide comparison: most-Powell-like vs least-Powell-like substantive
chunks from FOMC minutes. Designed for 16:9 Google Slides.
"""

from __future__ import annotations

import csv
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
SCORED = ROOT / "data" / "minutes_scored.csv"
OUT_PNG = ROOT / "classify" / "extreme_slide.png"

POW_COLOR = "#c8102e"
OTH_COLOR = "#1f6feb"
POW_FILL = "#fff0f0"
OTH_FILL = "#f0f5ff"

# (meeting_date, score-to-match-roughly, header_label)
TOP_PICKS = [
    ("2026-03-18", 0.756, "Forward-guidance stance"),
    ("2022-05-04", 0.683, "Committee policy action"),
    ("2021-06-16", 0.934, "Asset-purchase guidance"),
]
BOT_PICKS = [
    ("2021-06-16", -0.160, "Consumption data exposition"),
    ("2025-10-29", -0.127, "Cross-country inflation rundown"),
    ("2018-12-19", -0.140, "Sector-level housing report"),
]
BODY_CHARS = 340
BODY_WRAP = 58  # chars per line in the card


def pick_chunk(rows, meeting, target_score):
    cands = [r for r in rows if r["meeting_date"] == meeting]
    cands.sort(key=lambda r: abs(float(r["score"]) - target_score))
    return cands[0]


def clean_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    # If the chunk starts mid-word/mid-sentence (lowercase, comma, partial word
    # like "xtent", or odd punctuation), skip ahead to the first clean sentence
    # boundary within the first ~250 chars.
    starts_messy = bool(t) and (
        t[0].islower() or t[0] in ",;.:)"
        # leading word fragment with no space-separated context
        or (len(t) > 3 and t[0].isalpha() and not t[0].isupper() and t[:5].isalpha())
    )
    if starts_messy:
        i = t.find(". ")
        if 0 < i < 250:
            t = t[i + 2:]
    return t


def fit_text(t: str, max_chars: int) -> str:
    t = clean_text(t)
    if len(t) <= max_chars:
        return t
    cut = t[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > max_chars * 0.7:
        cut = cut[:last_space]
    return cut.rstrip(",;: ") + " …"


def draw_card(ax, x, y, w, h, header, score, body, color, fill):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        linewidth=1.6, edgecolor=color, facecolor=fill, zorder=2,
    )
    ax.add_patch(box)
    # header bar
    bar_h = 0.55
    bar = FancyBboxPatch(
        (x, y + h - bar_h), w, bar_h,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        linewidth=0, edgecolor="none", facecolor=color, zorder=3,
    )
    ax.add_patch(bar)
    ax.text(x + 0.25, y + h - bar_h / 2, header,
            fontsize=14, color="white", weight="bold",
            va="center", ha="left", zorder=4)
    ax.text(x + w - 0.25, y + h - bar_h / 2, f"score  {score:+.3f}",
            fontsize=14, color="white", weight="bold",
            va="center", ha="right", zorder=4, family="monospace")
    # body
    wrapped = textwrap.fill(body, BODY_WRAP, break_long_words=False)
    ax.text(x + 0.30, y + h - bar_h - 0.35, wrapped,
            fontsize=13.5, color="#111", family="serif",
            va="top", ha="left", zorder=4)


def main():
    rows = list(csv.DictReader(SCORED.open()))
    for r in rows:
        r["score"] = float(r["score"])

    top_rows = [(pick_chunk(rows, m, s), m, s, lbl) for (m, s, lbl) in TOP_PICKS]
    bot_rows = [(pick_chunk(rows, m, s), m, s, lbl) for (m, s, lbl) in BOT_PICKS]

    fig, ax = plt.subplots(figsize=(20, 11.25))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 11.25)
    ax.set_aspect("auto")
    ax.axis("off")

    # title
    ax.text(10, 10.85,
            "What does Powell sound like to the classifier?",
            ha="center", va="top", fontsize=26, weight="bold", color="#111")
    ax.text(10, 10.30,
            "Substantive policy chunks from anonymized FOMC minutes, "
            "scored by  logp_A − logp_B  (full corpus vs. Powell-redacted).",
            ha="center", va="top", fontsize=15, color="#444")

    # column headers
    ax.text(5.0, 9.55, "MOST Powell-like — Chair-voice forward guidance",
            ha="center", va="center", fontsize=18, weight="bold", color=POW_COLOR)
    ax.text(15.0, 9.55, "LEAST Powell-like — staff-voice data exposition",
            ha="center", va="center", fontsize=18, weight="bold", color=OTH_COLOR)

    # cards
    card_w = 9.2
    card_h = 2.65
    card_x_left = 0.4
    card_x_right = 10.4
    ys = [6.55, 3.75, 0.95]  # top-to-bottom card y-origins

    for (row, meet, score, lbl), y in zip(top_rows, ys):
        body = fit_text(row["text"], BODY_CHARS)
        header = f"{lbl}   ·   {meet}"
        draw_card(ax, card_x_left, y, card_w, card_h, header, row["score"], body,
                  POW_COLOR, POW_FILL)
    for (row, meet, score, lbl), y in zip(bot_rows, ys):
        body = fit_text(row["text"], BODY_CHARS)
        header = f"{lbl}   ·   {meet}"
        draw_card(ax, card_x_right, y, card_w, card_h, header, row["score"], body,
                  OTH_COLOR, OTH_FILL)

    # footnote
    ax.text(10, 0.30,
            "Score is per-token mean log-probability under Model A minus under Model B. "
            "256-token windows, stride 128. Rosters, voting blocks, and meeting-close "
            "passages excluded.",
            ha="center", va="center", fontsize=11, color="#666", style="italic")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT_PNG}")

    # echo what we picked
    print()
    for tag, picks in (("TOP", top_rows), ("BOT", bot_rows)):
        print(f"-- {tag} --")
        for row, meet, score, lbl in picks:
            print(f"  {meet}  score={row['score']:+.3f}  [{lbl}]")
            print(f"    {fit_text(row['text'], BODY_CHARS)[:140]}…")


if __name__ == "__main__":
    main()
