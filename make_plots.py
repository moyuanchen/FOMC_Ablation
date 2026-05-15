#!/usr/bin/env python3
"""Generate slide-ready plots about the raw FOMC transcript corpus.

Outputs PNGs to ./plots/. Stdlib + matplotlib + pandas.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
RED_DIR = Path("data/redacted")
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)

# Match the regexes used by redact_corpus.py.
POWELL_PREFIX = re.compile(r"^(?:CHAIR(?:MAN)?\s+POWELL|MR\.\s+POWELL)\.\s")
ANY_SPEAKER = re.compile(
    r"^(?:CHAIR(?:MAN)?|VICE\s+CHAIR(?:MAN)?|MR\.|MS\.|MRS\.|GOVERNOR|PRESIDENT|"
    r"UNIDENTIFIED\s+SPEAKER)\s+[A-Z][A-Z\s\.]*?\.\s"
)
SPEAKER_NAME = re.compile(
    r"^((?:CHAIR(?:MAN)?|VICE\s+CHAIR(?:MAN)?|MR\.|MS\.|MRS\.|GOVERNOR|PRESIDENT|"
    r"UNIDENTIFIED\s+SPEAKER)\s+[A-Z][A-Z\s\.]*?)\.\s"
)
POWELL_VARIANTS = {
    "CHAIR POWELL": re.compile(r"^CHAIR\s+POWELL\.\s"),
    "CHAIRMAN POWELL": re.compile(r"^CHAIRMAN\s+POWELL\.\s"),
    "MR. POWELL": re.compile(r"^MR\.\s+POWELL\.\s"),
}

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 160,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
})

POWELL_COLOR = "#c0392b"
OTHER_COLOR = "#34495e"
ACCENT = "#2980b9"
LIGHT = "#ecf0f1"


# ---------------------------------------------------------------- parse

def parse_transcript(path: Path) -> dict:
    """Walk a transcript line-by-line, recording per-turn stats."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    turns: list[dict] = []
    current = None
    for ln in lines:
        m = SPEAKER_NAME.match(ln)
        if m:
            if current is not None:
                turns.append(current)
            speaker = m.group(1).strip()
            is_powell = bool(POWELL_PREFIX.match(ln))
            current = {
                "speaker": speaker,
                "is_powell": is_powell,
                "lines": 1,
                "chars": len(ln),
            }
        else:
            if current is not None:
                current["lines"] += 1
                current["chars"] += len(ln)
            # otherwise pre-roster header lines; ignored.
    if current is not None:
        turns.append(current)
    return {
        "path": path,
        "date": path.stem.split("_")[1],  # YYYYMMDD
        "turns": turns,
    }


def parse_all() -> list[dict]:
    return [parse_transcript(p) for p in sorted(RAW_DIR.glob("transcript_*.txt"))]


# --------------------------------------------------------------- plots

def fmt_date(yyyymmdd: str) -> str:
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}"


def plot_turns_per_meeting(meetings: list[dict]) -> None:
    rows = []
    for m in meetings:
        powell_turns = sum(1 for t in m["turns"] if t["is_powell"])
        other_turns = sum(1 for t in m["turns"] if not t["is_powell"])
        rows.append({"date": fmt_date(m["date"]), "powell": powell_turns, "other": other_turns})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    ax.bar(x, df["other"], color=OTHER_COLOR, label="Other speakers")
    ax.bar(x, df["powell"], bottom=df["other"], color=POWELL_COLOR, label="Powell")
    ax.set_xticks(x)
    ax.set_xticklabels(df["date"], rotation=45, ha="right")
    ax.set_ylabel("Speaker turns")
    ax.set_title("Speaker turns per FOMC meeting (2018–2020)")

    total_powell = df["powell"].sum()
    total_other = df["other"].sum()
    ax.legend(
        title=f"Total: {total_powell:,} Powell, {total_other:,} other",
        loc="upper left",
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "01_turns_per_meeting.png", bbox_inches="tight")
    plt.close(fig)


def plot_powell_share(meetings: list[dict]) -> None:
    powell_lines = 0
    other_lines = 0
    powell_turns = 0
    other_turns = 0
    powell_chars = 0
    other_chars = 0
    for m in meetings:
        for t in m["turns"]:
            if t["is_powell"]:
                powell_turns += 1
                powell_lines += t["lines"]
                powell_chars += t["chars"]
            else:
                other_turns += 1
                other_lines += t["lines"]
                other_chars += t["chars"]

    metrics = [
        ("Turns", powell_turns, other_turns),
        ("Lines", powell_lines, other_lines),
        ("Characters", powell_chars, other_chars),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(metrics))
    totals = [p + o for _, p, o in metrics]
    powell_pct = [p / tot * 100 for (_, p, _), tot in zip(metrics, totals)]
    other_pct = [100 - pp for pp in powell_pct]

    ax.barh(y, powell_pct, color=POWELL_COLOR, label="Powell")
    ax.barh(y, other_pct, left=powell_pct, color=OTHER_COLOR, label="Other speakers")
    for i, ((label, p, o), pp) in enumerate(zip(metrics, powell_pct)):
        ax.text(pp / 2, i, f"{pp:.1f}%\n{p:,}", ha="center", va="center",
                color="white", fontsize=10, fontweight="bold")
        ax.text(pp + (100 - pp) / 2, i, f"{100 - pp:.1f}%\n{o:,}", ha="center",
                va="center", color="white", fontsize=10, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in metrics])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of corpus (%)")
    ax.set_title("Powell's share of the FOMC corpus")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "02_powell_share.png", bbox_inches="tight")
    plt.close(fig)


def plot_variant_breakdown(meetings: list[dict]) -> None:
    # Count Powell variant by meeting.
    variant_by_date: dict[str, Counter] = defaultdict(Counter)
    overall = Counter()
    for m in meetings:
        d = fmt_date(m["date"])
        for t in m["turns"]:
            if not t["is_powell"]:
                continue
            for name, pat in POWELL_VARIANTS.items():
                # Reconstruct first line: we only kept speaker; re-match prefix.
                if pat.match(t["speaker"] + ". "):
                    variant_by_date[d][name] += 1
                    overall[name] += 1
                    break
            else:
                variant_by_date[d]["OTHER"] += 1
                overall["OTHER"] += 1

    dates = sorted(variant_by_date)
    variants_in_order = ["MR. POWELL", "CHAIRMAN POWELL", "CHAIR POWELL"]
    colors = {"MR. POWELL": "#7f8c8d", "CHAIRMAN POWELL": "#e67e22", "CHAIR POWELL": POWELL_COLOR}

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(dates))
    bottoms = np.zeros(len(dates))
    for v in variants_in_order:
        vals = np.array([variant_by_date[d].get(v, 0) for d in dates])
        ax.bar(x, vals, bottom=bottoms, color=colors[v],
               label=f"{v} ({overall[v]:,})")
        bottoms += vals
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right")
    ax.set_ylabel("Powell speaker turns")
    ax.set_title("How Powell is named in transcripts: MR. → CHAIRMAN → CHAIR")
    ax.legend(loc="upper left", frameon=False, title="Variant (total)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "03_powell_variants.png", bbox_inches="tight")
    plt.close(fig)


def plot_turn_length_hist(meetings: list[dict]) -> None:
    powell_lengths = []
    other_lengths = []
    for m in meetings:
        for t in m["turns"]:
            (powell_lengths if t["is_powell"] else other_lengths).append(t["lines"])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.logspace(0, np.log10(max(max(powell_lengths), max(other_lengths)) + 1), 30)
    def med(xs): n = int(np.median(xs)); return f"{n} line" + ("" if n == 1 else "s")
    ax.hist(other_lengths, bins=bins, color=OTHER_COLOR, alpha=0.65,
            label=f"Other speakers (n={len(other_lengths):,}, median {med(other_lengths)})")
    ax.hist(powell_lengths, bins=bins, color=POWELL_COLOR, alpha=0.75,
            label=f"Powell (n={len(powell_lengths):,}, median {med(powell_lengths)})")
    ax.set_xscale("log")
    ax.set_xlabel("Lines per turn (log scale)")
    ax.set_ylabel("Number of turns")
    ax.set_title("Distribution of turn lengths — Powell vs. other speakers")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "04_turn_length_hist.png", bbox_inches="tight")
    plt.close(fig)


def plot_redaction_diagram() -> None:
    """Side-by-side raw vs redacted excerpt with context on both sides.

    Layout: previous speaker (kept) -> multi-line Powell turn (dropped) ->
    next speaker (kept, possibly with name sub).
    """
    raw_path = RAW_DIR / "transcript_20180321.txt"
    raw_lines = raw_path.read_text(encoding="utf-8").splitlines()

    # Find an excerpt with: previous speaker tail + multi-line Powell turn +
    # next speaker continuation. We want a "Powell" name mention nearby if
    # possible.
    PRE_CTX = 3   # lines of previous speaker context
    POST_CTX = 3  # lines of next speaker context
    chosen = None  # (powell_start, powell_end, prev_speaker_start)
    for i, ln in enumerate(raw_lines):
        if not POWELL_PREFIX.match(ln):
            continue
        # find end of Powell turn
        j = i + 1
        cont = 0
        while j < len(raw_lines) and not ANY_SPEAKER.match(raw_lines[j]):
            cont += 1
            j += 1
        if cont < 3 or cont > 6:
            continue  # want a clearly multi-line but not huge turn
        if j >= len(raw_lines):
            continue
        # find previous speaker line
        k = i - 1
        while k >= 0 and not SPEAKER_NAME.match(raw_lines[k]):
            k -= 1
        if k < 0:
            continue
        # Prefer excerpts where the next speaker's lines contain "Powell".
        next_block = "\n".join(raw_lines[j:j + POST_CTX + 1])
        if "Powell" in next_block:
            chosen = (i, j, k)
            break
        if chosen is None:
            chosen = (i, j, k)

    if chosen is None:
        excerpt_raw = raw_lines[80:96]
    else:
        i, j, k = chosen
        prev_start = max(k, i - PRE_CTX - 1)
        post_end = min(j + POST_CTX + 1, len(raw_lines))
        excerpt_raw = raw_lines[prev_start:post_end]

    # Apply redaction rules locally for an aligned side-by-side.
    in_powell = False
    excerpt_red: list[tuple[str, str]] = []  # (line, status)
    name_pats = [re.compile(r"Chair Powell"), re.compile(r"Chairman Powell"),
                 re.compile(r"Mr\.\s+Powell"), re.compile(r"\bPowell\b")]
    for ln in excerpt_raw:
        if POWELL_PREFIX.match(ln):
            in_powell = True
            excerpt_red.append((ln, "drop"))
            continue
        if ANY_SPEAKER.match(ln):
            in_powell = False
            new = ln
            for pat in name_pats:
                new = pat.sub("[REDACTED]", new)
            excerpt_red.append((new, "sub" if new != ln else "keep"))
            continue
        if in_powell:
            excerpt_red.append((ln, "drop"))
        else:
            new = ln
            for pat in name_pats:
                new = pat.sub("[REDACTED]", new)
            excerpt_red.append((new, "sub" if new != ln else "keep"))

    def wrap(s: str, n: int = 62) -> list[str]:
        """Simple word-wrap so long lines stay readable at large font."""
        if len(s) <= n:
            return [s]
        out, cur = [], ""
        for word in s.split(" "):
            if cur and len(cur) + 1 + len(word) > n:
                out.append(cur)
                cur = "    " + word  # continuation indent
            else:
                cur = (cur + " " + word).strip() if cur else word
        if cur:
            out.append(cur)
        return out

    # Pre-compute wrapped rows for both panes so vertical heights match.
    rows: list[tuple[list[str], str, str]] = []  # (wrapped, status_raw, status_red)
    for raw_ln, (red_ln, status) in zip(excerpt_raw, excerpt_red):
        is_powell_prefix = bool(POWELL_PREFIX.match(raw_ln))
        # Raw-side status: drop = Powell content
        if status == "drop":
            raw_status = "drop"
        elif SPEAKER_NAME.match(raw_ln):
            raw_status = "speaker"
        else:
            raw_status = "keep"
        wrapped_raw = wrap(raw_ln)
        wrapped_red = wrap(red_ln)
        # pad shorter side with empty strings so rows align
        nrow = max(len(wrapped_raw), len(wrapped_red))
        wrapped_raw += [""] * (nrow - len(wrapped_raw))
        wrapped_red += [""] * (nrow - len(wrapped_red))
        rows.append((wrapped_raw, wrapped_red, raw_status, status))

    # Flatten to per-row list of (text_raw, text_red, raw_status, red_status)
    flat_rows: list[tuple[str, str, str, str]] = []
    for wr, wd, rs, rd in rows:
        for a, b in zip(wr, wd):
            flat_rows.append((a, b, rs, rd))

    total_rows = len(flat_rows)
    fig_h = max(7.5, 0.42 * total_rows + 1.6)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(17, fig_h))
    for ax, title in [(axL, "RAW transcript"), (axR, "After redaction")]:
        ax.set_title(title, fontsize=16, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    line_h = 0.94 / total_rows
    y_top = 0.97
    mono = {"family": "monospace", "fontsize": 13}

    def draw_row(ax, idx: int, text: str, status: str, *, side: str) -> None:
        y = y_top - idx * line_h
        bg = "white"
        text_color = "black"
        strike = False
        if side == "raw":
            if status == "drop":
                bg = "#fdecea"  # pink for Powell turn
            elif status == "speaker":
                bg = LIGHT
        else:  # redacted side
            if status == "drop":
                bg = "#f5f5f5"
                text_color = "#bdbdbd"
                strike = True
            elif status == "sub":
                bg = "#fff7d6"
        ax.add_patch(mpatches.Rectangle((0.005, y - line_h * 0.92), 0.99,
                                         line_h * 0.92, color=bg, lw=0))
        ax.text(0.015, y - line_h * 0.5, text, va="center",
                color=text_color, **mono)
        if strike and text.strip():
            ax.plot([0.015, 0.985], [y - line_h * 0.5, y - line_h * 0.5],
                    color="#bdbdbd", lw=0.8)

    for idx, (a, b, rs, rd) in enumerate(flat_rows):
        draw_row(axL, idx, a, rs, side="raw")
        draw_row(axR, idx, b, rd, side="red")

    legend_handles = [
        mpatches.Patch(color="#fdecea", label="Powell turn (dropped entirely)"),
        mpatches.Patch(color="#fff7d6", label="Name mention → [REDACTED]"),
        mpatches.Patch(color=LIGHT, label="Other speaker (kept)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, -0.01), fontsize=13)
    fig.suptitle(
        "Redaction in action: drop whole Powell turns, then sub remaining name mentions",
        fontweight="bold", fontsize=16,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(PLOT_DIR / "05_redaction_diagram.png", bbox_inches="tight")
    plt.close(fig)


def plot_architecture() -> None:
    """Two-panel nanoGPT architecture diagram: main pipeline + transformer block.

    Left panel: the model as a node-and-arrow pipeline.
    Right panel: an exploded view of one transformer block (residual structure).
    """
    V, C, L, H, D = 50257, 256, 6, 6, 384
    ff = 4 * D
    token_emb = V * D
    pos_emb = C * D
    per_block = (3 * D * D + D * D) + (D * ff + ff * D) + 2 * D
    blocks_total = L * per_block
    final_ln = D
    total = token_emb + pos_emb + blocks_total + final_ln  # lm_head weight-tied

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.05)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])
    for ax in (axL, axR):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 14)
        ax.axis("off")

    fig.suptitle("nanoGPT architecture — Model A & B share the same definition",
                 fontsize=20, fontweight="bold", y=0.985)
    fig.text(0.5, 0.948,
             f"6 layers × 6 heads × d_model 384 · context 256 · ~{total/1e6:.1f}M params · GPT-2 BPE tokenizer",
             ha="center", fontsize=14, color="#444")

    # ---------------------- Left panel: pipeline
    axL.set_title("Forward pass", fontsize=17, fontweight="bold", pad=14)

    def node(ax, cx, cy, w, h, text, sub="", color="#d6eaf8",
             edgecolor="#34495e", params=None):
        ax.add_patch(mpatches.FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            linewidth=1.8, edgecolor=edgecolor, facecolor=color))
        if sub:
            ax.text(cx, cy + 0.18, text, ha="center", va="center",
                    fontsize=15, fontweight="bold")
            ax.text(cx, cy - 0.22, sub, ha="center", va="center",
                    fontsize=12, color="#555", style="italic")
        else:
            ax.text(cx, cy, text, ha="center", va="center",
                    fontsize=15, fontweight="bold")
        if params is not None:
            label = "weight-tied" if params == "tied" else f"{params/1e6:.2f}M"
            ax.text(cx + w / 2 + 0.25, cy, label, ha="left", va="center",
                    fontsize=12, color="#666", family="monospace")

    def arrow(ax, x, y1, y2, color="#555"):
        ax.annotate("", xy=(x, y2), xytext=(x, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                                    mutation_scale=18))

    cx = 5
    nw, nh = 6.6, 0.95

    # nodes top → bottom (forward pass downward)
    layout = [
        (12.7, "Input tokens", f"BPE ids, length {C}", "#ecf0f1", None),
        (11.3, "Token embedding", f"{V:,} × {D}", "#d6eaf8", token_emb),
        (10.0, "+ Positional embedding", f"{C} × {D}", "#d6eaf8", pos_emb),
        (8.4, f"Transformer block × {L}",
         f"see right panel  ({per_block/1e6:.2f}M each)",
         "#fdecea", blocks_total),
        (6.6, "Final LayerNorm", "", "#d6eaf8", final_ln),
        (5.3, "Linear → vocab logits", f"output: {V:,}-way", "#d6eaf8", "tied"),
        (4.0, "Softmax → P(next token)", "", "#d6eaf8", None),
        (2.5, "Cross-entropy loss", "−log P(target)", "#fff7d6", None),
    ]
    for cy, text, sub, color, params in layout:
        h = 1.1 if sub else 0.8
        node(axL, cx, cy, nw, h, text, sub, color, params=params)

    # arrows between adjacent nodes
    pair_gaps = []
    prev_cy = None
    for cy, text, sub, *_ in layout:
        h = 1.1 if sub else 0.8
        if prev_cy is not None:
            pair_gaps.append((prev_cy - prev_h / 2, cy + h / 2))
        prev_cy, prev_h = cy, h
    for y1, y2 in pair_gaps:
        arrow(axL, cx, y1, y2)

    # Highlight transformer block on the left — and dashed connector to right panel
    axL.annotate("", xy=(10.05, 8.4), xytext=(8.3, 8.4),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8,
                                 linestyle="--"))

    # ---------------------- Right panel: transformer block detail
    axR.set_title(f"One transformer block (×{L})", fontsize=17,
                  fontweight="bold", pad=14, color="#c0392b")

    # encapsulate block in a faint pink rectangle
    axR.add_patch(mpatches.FancyBboxPatch((0.7, 1.6), 8.6, 10.4,
        boxstyle="round,pad=0.1,rounding_size=0.25",
        linewidth=2.0, edgecolor="#c0392b", facecolor="#fdecea", alpha=0.35))

    # nodes
    def rnode(cy, text, sub="", color="#ffffff", w=5.2, h=0.95):
        node(axR, 5, cy, w, h, text, sub, color, edgecolor="#7f0e0e")

    rnode(12.7, "input  x", color="#ecf0f1", w=3.6, h=0.7)
    rnode(11.4, "LayerNorm", w=4.4)
    rnode(10.0, "Multi-head self-attention",
          f"6 heads · d_head 64 · causal mask", w=6.4, h=1.1)
    rnode(8.5, "+ residual", color="#fff7d6", w=3.0, h=0.7)
    rnode(7.0, "LayerNorm", w=4.4)
    rnode(5.5, "MLP", f"{D} → {ff} → {D}  (GELU, dropout 0.2)", w=6.4, h=1.1)
    rnode(4.0, "+ residual", color="#fff7d6", w=3.0, h=0.7)
    rnode(2.5, "output  →  next block", color="#ecf0f1", w=4.6, h=0.7)

    # forward arrows along the spine
    for y1, y2 in [(12.35, 11.88), (10.92, 10.55), (9.45, 8.85),
                   (8.15, 7.48), (6.52, 6.05), (4.95, 4.35), (3.65, 2.85)]:
        arrow(axR, 5.0, y1, y2)

    # residual skip lines — route to the right of the spine, clear of all boxes.
    # The widest spine boxes (attn/MLP) span x=1.8 to x=8.2, so skip rail at 8.7.
    def skip(y_in, y_out, x_in_right, x_out_right, x_rail=8.8):
        # tap-out from right edge of source box
        axR.plot([x_in_right, x_rail], [y_in, y_in], color="#27ae60", lw=2.3)
        # vertical rail
        axR.plot([x_rail, x_rail], [y_in, y_out], color="#27ae60", lw=2.3)
        # arrow into right edge of destination box
        axR.annotate("", xy=(x_out_right + 0.02, y_out),
                     xytext=(x_rail, y_out),
                     arrowprops=dict(arrowstyle="-|>", color="#27ae60",
                                     lw=2.3, mutation_scale=16))

    # Source boxes:  "input x" w=3.6 → right edge 5+3.6/2 = 6.8
    #                "+ residual" #1 (y=8.5) w=3.0 → right edge 6.5
    # Destination boxes (the two "+ residual" nodes) right edge 6.5
    skip(12.7, 8.5, x_in_right=6.8, x_out_right=6.5)
    skip(8.5, 4.0, x_in_right=6.5, x_out_right=6.5)

    # Legend for skip arrow
    axR.text(8.95, 6.25, "skip\nconnection", color="#27ae60", fontsize=12,
             fontweight="bold", ha="left", va="center")

    fig.savefig(PLOT_DIR / "07_architecture.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def plot_param_breakdown() -> None:
    V, C, L, D = 50257, 256, 6, 384
    ff = 4 * D
    token_emb = V * D
    pos_emb = C * D
    attn_per = 3 * D * D + D * D
    mlp_per = D * ff + ff * D
    ln_per = 2 * D
    attn_total = L * attn_per
    mlp_total = L * mlp_per
    ln_total = L * ln_per + D

    items = [
        ("Token embedding (50,257 × 384)", token_emb, "#3498db"),
        ("MLP blocks (6 ×)", mlp_total, "#c0392b"),
        ("Attention blocks (6 ×)", attn_total, "#e67e22"),
        ("Positional embedding (256 × 384)", pos_emb, "#9b59b6"),
        ("LayerNorm × 13", ln_total, "#95a5a6"),
    ]
    items.sort(key=lambda x: -x[1])
    total = sum(v for _, v, _ in items)

    fig, ax = plt.subplots(figsize=(11, 5))
    y = np.arange(len(items))[::-1]
    labels = [f"{name}" for name, _, _ in items]
    values = [v / 1e6 for _, v, _ in items]
    colors = [c for _, _, c in items]
    bars = ax.barh(y, values, color=colors)
    for i, (b, (name, v, _)) in enumerate(zip(bars, items)):
        pct = 100 * v / total
        ax.text(b.get_width() + 0.3, b.get_y() + b.get_height() / 2,
                f"{v/1e6:.2f}M  ({pct:.1f}%)", va="center", fontsize=11)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Parameters (millions)")
    ax.set_xlim(0, max(values) * 1.28)
    ax.set_title(f"Where the {total/1e6:.1f}M parameters live — "
                 f"the GPT-2 vocab embedding dominates")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "08_param_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def parse_train_log(path: Path) -> dict:
    """Pull per-step train/val loss and per-iter train loss from a nanoGPT log."""
    text = path.read_text(encoding="utf-8")
    step_re = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)", re.M)
    iter_re = re.compile(r"^iter (\d+): loss ([\d.]+),", re.M)
    eval_steps, eval_train, eval_val = [], [], []
    for m in step_re.finditer(text):
        eval_steps.append(int(m.group(1)))
        eval_train.append(float(m.group(2)))
        eval_val.append(float(m.group(3)))
    iters, iter_loss = [], []
    for m in iter_re.finditer(text):
        iters.append(int(m.group(1)))
        iter_loss.append(float(m.group(2)))
    return {"eval_steps": eval_steps, "eval_train": eval_train, "eval_val": eval_val,
            "iters": iters, "iter_loss": iter_loss}


def plot_loss_curves() -> None:
    a = parse_train_log(Path("nanoGPT/out-fomc-full-v2/train.log"))
    b = parse_train_log(Path("nanoGPT/out-fomc-redacted-v2/train.log"))

    def smooth(xs, k=10):
        if len(xs) < k:
            return xs
        return np.convolve(xs, np.ones(k) / k, mode="valid")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, run, name, color, marker in [
        (axes[0], a, "Model A (full corpus)", POWELL_COLOR, "o"),
        (axes[1], b, "Model B (redacted)", ACCENT, "s"),
    ]:
        ax.plot(run["iters"][9:], smooth(run["iter_loss"]), color=color,
                alpha=0.2, lw=1)
        ax.plot(run["eval_steps"], run["eval_train"], color=color, lw=2.2,
                marker=marker, ms=5, label="train loss")
        ax.plot(run["eval_steps"], run["eval_val"], color=color, lw=2.2,
                ls="--", marker=marker, ms=5, label="val loss")

        idx = int(np.argmin(run["eval_val"]))
        bs, bv = run["eval_steps"][idx], run["eval_val"][idx]
        ts = run["eval_train"][idx]
        ax.scatter([bs], [bv], s=140, facecolor="none", edgecolor=color, lw=2.2,
                   zorder=5)
        ax.annotate(f"best val: {bv:.3f}  @ iter {bs}\nfinal train: {ts:.3f}",
                    xy=(bs, bv), xytext=(bs - 2400, bv + 2.0),
                    fontsize=12, color=color, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5))

        ax.set_xlabel("Training iteration", fontsize=12)
        ax.set_title(name, fontsize=14, fontweight="bold", color=color, pad=10)
        ax.legend(loc="center right", frameon=False, fontsize=12)
        ax.grid(alpha=0.3)
        ax.set_ylim(2, 11.5)
        ax.set_xlim(-200, 5300)

    axes[0].set_ylabel("Cross-entropy loss (nats / token)", fontsize=12)
    fig.suptitle("Training curves — 5,000 iters on Apple MPS",
                 fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "09_loss_curves.png", bbox_inches="tight")
    plt.close(fig)


STOPWORDS = set("""
a an the and or but if then else of in on at to from by for with as is are was
were be been being have has had do does did doing will would shall should can
could may might must i you he she it we they them us our your his her its their
me him my mine yours hers theirs this that these those there here what when
where why how which who whom whose so not no nor too very just only also any
some all most more less much many few each every either neither own same other
another such per via about into onto upon out off over under again further once
than between through during before after above below up down because while
whether well still yet ever never always sometimes often rarely also however
therefore thus hence else not s t re ve d ll m don doesn didn won wouldn
couldn shouldn isn aren wasn weren haven hasn hadn n you ve you re it s
say said get got go went one two three four five six seven eight nine ten
think know like want make made take took thing things stuff really actually
let us okay yes know look see way going around back come back put again away
both whose whose
""".split())

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’]+")


def collect_powell_text(meetings: list[dict]) -> str:
    """Concatenate every line of every Powell speaker turn across all transcripts."""
    chunks: list[str] = []
    for m in meetings:
        text = (RAW_DIR / m["path"].name).read_text(encoding="utf-8")
        in_powell = False
        for ln in text.splitlines():
            if POWELL_PREFIX.match(ln):
                in_powell = True
                # strip the speaker prefix
                ln = POWELL_PREFIX.sub("", ln)
                chunks.append(ln)
                continue
            if ANY_SPEAKER.match(ln):
                in_powell = False
                continue
            if in_powell:
                chunks.append(ln)
    return " ".join(chunks)


def plot_powell_word_freq(meetings: list[dict]) -> None:
    """Top-N most frequent content words in Powell's spoken turns."""
    text = collect_powell_text(meetings)
    words = [w.lower() for w in WORD_RE.findall(text)]
    words = [w for w in words if w not in STOPWORDS and len(w) >= 3]
    counts = Counter(words)
    top = counts.most_common(5)
    total_words = sum(counts.values())

    fig, ax = plt.subplots(figsize=(11, 5.2))
    labels = [w for w, _ in top]
    values = [c for _, c in top]
    palette = ["#c0392b", "#e67e22", "#d4a017", "#16a085", "#2980b9"]
    bars = ax.bar(range(len(top)), values, color=palette[: len(top)])
    for b, (w, c) in zip(bars, top):
        pct = 100 * c / total_words
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(values) * 0.015,
                f"{c:,}\n({pct:.2f}%)", ha="center", va="bottom",
                fontsize=12, fontweight="bold")
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels, fontsize=15, fontweight="bold")
    ax.set_ylabel("Occurrences", fontsize=12)
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_title(
        f"Top 5 content words in Powell's FOMC speech turns  "
        f"({total_words:,} non-stopword tokens, 24 meetings)",
        fontsize=13,
    )
    ax.grid(axis="y", alpha=0.3)

    # Footnote listing the next 10 for context.
    runner_up = counts.most_common(15)[5:15]
    rest = "   ".join(f"{w} ({c})" for w, c in runner_up)
    fig.text(0.5, -0.02,
             f"Next 10: {rest}",
             ha="center", fontsize=10, color="#555", style="italic")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "11_powell_word_freq.png", bbox_inches="tight")
    plt.close(fig)

    # Print to stdout for the deck.
    print("\nTop Powell content words:")
    for w, c in top:
        print(f"  {w:>14}  {c:>5}")


def plot_overfit_gap() -> None:
    a = parse_train_log(Path("nanoGPT/out-fomc-full-v2/train.log"))
    b = parse_train_log(Path("nanoGPT/out-fomc-redacted-v2/train.log"))

    fig, ax = plt.subplots(figsize=(11, 4.8))
    gap_a = np.array(a["eval_val"]) - np.array(a["eval_train"])
    gap_b = np.array(b["eval_val"]) - np.array(b["eval_train"])
    ax.plot(a["eval_steps"], gap_a, color=POWELL_COLOR, lw=2, marker="o",
            ms=4, label="Model A (full)")
    ax.plot(b["eval_steps"], gap_b, color=ACCENT, lw=2, marker="s",
            ms=4, label="Model B (redacted)")
    ax.axhline(0, color="#999", lw=0.8)
    ax.fill_between(a["eval_steps"], 0, gap_a, color=POWELL_COLOR, alpha=0.08)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("val − train loss")
    ax.set_title("Overfitting gap — desired regime for a memorization demo")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "10_overfit_gap.png", bbox_inches="tight")
    plt.close(fig)


def plot_corpus_shrink(meetings: list[dict]) -> None:
    """Per-meeting bytes raw vs redacted + totals."""
    rows = []
    for m in meetings:
        d = m["date"]
        raw = (RAW_DIR / f"transcript_{d}.txt").stat().st_size
        red = (RED_DIR / f"transcript_{d}.txt").stat().st_size
        rows.append({"date": fmt_date(d), "raw": raw, "redacted": red})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    w = 0.4
    ax.bar(x - w / 2, df["raw"] / 1024, width=w, color=OTHER_COLOR, label="Raw")
    ax.bar(x + w / 2, df["redacted"] / 1024, width=w, color=POWELL_COLOR, label="Redacted")
    ax.set_xticks(x)
    ax.set_xticklabels(df["date"], rotation=45, ha="right")
    ax.set_ylabel("Size (KB)")
    total_raw = df["raw"].sum() / 1024 / 1024
    total_red = df["redacted"].sum() / 1024 / 1024
    shrink_pct = (1 - total_red / total_raw) * 100
    ax.set_title(f"Corpus size per meeting — redaction removes {shrink_pct:.1f}% "
                 f"({total_raw:.2f} MB → {total_red:.2f} MB)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "06_corpus_shrink.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- main

def main() -> int:
    meetings = parse_all()

    plot_turns_per_meeting(meetings)
    plot_powell_share(meetings)
    plot_variant_breakdown(meetings)
    plot_turn_length_hist(meetings)
    plot_redaction_diagram()
    plot_corpus_shrink(meetings)
    plot_architecture()
    plot_param_breakdown()
    plot_loss_curves()
    plot_overfit_gap()
    plot_powell_word_freq(meetings)

    # Print summary numbers for the slide deck.
    total_meetings = len(meetings)
    powell_turns = sum(1 for m in meetings for t in m["turns"] if t["is_powell"])
    other_turns = sum(1 for m in meetings for t in m["turns"] if not t["is_powell"])
    powell_lines = sum(t["lines"] for m in meetings for t in m["turns"] if t["is_powell"])
    other_lines = sum(t["lines"] for m in meetings for t in m["turns"] if not t["is_powell"])
    longest = max((t for m in meetings for t in m["turns"] if t["is_powell"]),
                  key=lambda t: t["lines"])
    print(f"Meetings parsed: {total_meetings}")
    print(f"Powell turns:    {powell_turns:,}  ({100*powell_turns/(powell_turns+other_turns):.1f}%)")
    print(f"Other turns:     {other_turns:,}")
    print(f"Powell lines:    {powell_lines:,}  ({100*powell_lines/(powell_lines+other_lines):.1f}%)")
    print(f"Longest Powell turn: {longest['lines']} lines")
    print(f"Plots written to {PLOT_DIR.resolve()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
