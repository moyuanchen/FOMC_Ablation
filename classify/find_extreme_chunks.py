"""Find the most-Powell-like and least-Powell-like *substantive* chunks across
all FOMC minutes.

Substantive = policy discussion prose. We exclude:
  - attendance preamble (chunks before the first section header)
  - roster-like chunks (≥3 role keywords)
  - voting / procedural / meeting-close blocks
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCORED = ROOT / "data" / "minutes_scored.csv"
MIN_DIR = ROOT / "data" / "minutes"
OUT_MD = ROOT / "classify" / "extreme_chunks.md"

SECTION_MARKERS = (
    "Developments in Financial Markets and Open Market Operations",
    "Developments in Financial Markets",
    "Staff Review of the Economic Situation",
)

# Roster filter (same as analyze_minutes.py)
ROSTER_PATTERNS = re.compile(
    r"(?:Division of|Reserve Bank of|Office of the|, Board\b|Federal Reserve Bank|"
    r"Senior Associate|Senior Vice|Special Adviser|Principal Economist|Assistant Director|"
    r"Deputy Director|Deputy Manager|General Counsel|Section Chief|Group Manager|"
    r"Special Assistant|Project Manager)"
)

# Voting / procedural / housekeeping
PROC_PATTERNS = re.compile(
    r"(?:Voting for this action|Voting against this action|"
    r"voted unanimously to|voted to (?:approve|maintain|leave)|"
    r"meeting adjourned|next meeting of the Committee|"
    r"Notation Vote|^Attendance\b|"
    r"Jerome H\.?\s*Powell,\s*Chair|John C\. Williams,\s*Vice Chair|"
    r"primary credit rate|reserve balances at)",
    re.MULTILINE,
)


def policy_start_offset(text: str) -> int:
    for m in SECTION_MARKERS:
        idx = text.find(m)
        if idx > 0:
            return idx
    return 0


def is_substantive(text: str) -> bool:
    if len(ROSTER_PATTERNS.findall(text)) >= 3:
        return False
    if len(PROC_PATTERNS.findall(text)) >= 2:
        return False
    return True


def main():
    policy_starts: dict[str, int] = {}
    for p in MIN_DIR.glob("minutes_*.txt"):
        ymd = p.stem.replace("minutes_", "")
        date_str = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        policy_starts[date_str] = policy_start_offset(p.read_text("utf-8"))

    rows = list(csv.DictReader(SCORED.open()))
    for r in rows:
        r["score"] = float(r["score"])
        r["logprob_A"] = float(r["logprob_A"])
        r["logprob_B"] = float(r["logprob_B"])
        r["char_start"] = int(r["char_start"])
        r["char_end"] = int(r["char_end"])

    keep = []
    for r in rows:
        ps = policy_starts.get(r["meeting_date"], 0)
        if r["char_start"] < ps:
            continue
        if not is_substantive(r["text"]):
            continue
        keep.append(r)

    print(f"kept {len(keep):,} substantive chunks out of {len(rows):,}\n")

    keep.sort(key=lambda r: -r["score"])
    top = keep[:10]
    bot = list(reversed(keep[-10:]))  # show least-Powell first

    def fmt(rs, header):
        print(header)
        print("-" * len(header))
        for rank, r in enumerate(rs, 1):
            text_one_line = " ".join(r["text"].split())
            print(f"  {rank:>2}. {r['meeting_date']}  score={r['score']:+.3f}  "
                  f"(A={r['logprob_A']:+.3f}, B={r['logprob_B']:+.3f})")
            print(f"      {text_one_line[:200]}...")
            print()

    fmt(top, "TOP-10 MOST POWELL-LIKE (highest score):")
    fmt(bot, "BOTTOM-10 LEAST POWELL-LIKE (lowest score):")

    # write a clean markdown report with full text
    md = ["# Extreme substantive chunks: Powell-likeness in FOMC minutes\n",
          f"Filtered to {len(keep):,} substantive policy-discussion chunks "
          f"(rosters, voting blocks, and meeting-close passages excluded).\n",
          "score = mean_logprob_A − mean_logprob_B  (256-token window, stride 128)\n",
          "## Top 10 most Powell-like\n"]
    for rank, r in enumerate(top, 1):
        md.append(f"### {rank}. {r['meeting_date']}  —  score {r['score']:+.3f}  "
                  f"(logp_A {r['logprob_A']:+.3f}, logp_B {r['logprob_B']:+.3f})\n")
        md.append("```\n" + r["text"].strip() + "\n```\n")
    md.append("## Bottom 10 least Powell-like\n")
    for rank, r in enumerate(bot, 1):
        md.append(f"### {rank}. {r['meeting_date']}  —  score {r['score']:+.3f}  "
                  f"(logp_A {r['logprob_A']:+.3f}, logp_B {r['logprob_B']:+.3f})\n")
        md.append("```\n" + r["text"].strip() + "\n```\n")
    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
