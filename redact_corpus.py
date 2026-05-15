#!/usr/bin/env python3
"""Build Powell-ablated corpus from FOMC transcripts.

Two passes:
  1. Drop every speaker turn where Powell is the active speaker
     (CHAIR POWELL., CHAIRMAN POWELL., MR. POWELL. + continuation lines
     until the next speaker prefix).
  2. Replace all remaining Powell name mentions with [REDACTED].

Input:
    data/raw/transcript_YYYYMMDD.txt
    data/corpus.txt

Output:
    data/redacted/transcript_YYYYMMDD.txt    (mirror of raw/, per-meeting)
    data/corpus_redacted.txt                 (concatenated, for Model B training)
    data/redaction_sample.txt                (diff sample for human spot-check)

Stdlib only.
"""

import re
import sys
from pathlib import Path

RAW_DIR = Path("data/raw")
RED_DIR = Path("data/redacted")
CORPUS = Path("data/corpus.txt")
CORPUS_RED = Path("data/corpus_redacted.txt")
SAMPLE = Path("data/redaction_sample.txt")
SAMPLE_FILE = "transcript_20180321.txt"

POWELL_PREFIX = re.compile(r"^(?:CHAIR(?:MAN)?\s+POWELL|MR\.\s+POWELL)\.\s")
ANY_SPEAKER = re.compile(
    r"^(?:CHAIR(?:MAN)?|VICE\s+CHAIR(?:MAN)?|MR\.|MS\.|MRS\.|GOVERNOR|PRESIDENT|UNIDENTIFIED\s+SPEAKER)\s+[A-Z][A-Z\s\.]*?\.\s"
)

NAME_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"Jerome H\.\s*Powell"), "[REDACTED]"),
    (re.compile(r"Chairman Powell"), "[REDACTED]"),
    (re.compile(r"Chair Powell"), "[REDACTED]"),
    (re.compile(r"Mr\.\s+Powell"), "[REDACTED]"),
    (re.compile(r"\bPowell\b"), "[REDACTED]"),
]


def drop_powell_turns(text: str) -> tuple[str, int, int]:
    """Pass 1. Returns (output_text, dropped_turn_count, dropped_line_count)."""
    in_powell = False
    out: list[str] = []
    dropped_turns = 0
    dropped_lines = 0
    for line in text.splitlines(keepends=True):
        if POWELL_PREFIX.match(line):
            if not in_powell:
                dropped_turns += 1
            in_powell = True
            dropped_lines += 1
            continue
        if ANY_SPEAKER.match(line):
            in_powell = False
            out.append(line)
            continue
        if in_powell:
            dropped_lines += 1
            continue
        out.append(line)
    return "".join(out), dropped_turns, dropped_lines


def replace_names(text: str) -> tuple[str, int]:
    """Pass 2. Returns (output_text, total_substitution_count)."""
    total = 0
    for pat, repl in NAME_SUBS:
        text, n = pat.subn(repl, text)
        total += n
    return text, total


def redact(text: str) -> tuple[str, dict[str, int]]:
    pass1, turns, lines = drop_powell_turns(text)
    pass2, subs = replace_names(pass1)
    return pass2, {
        "turns_dropped": turns,
        "lines_dropped": lines,
        "name_subs": subs,
        "in_chars": len(text),
        "out_chars": len(pass2),
    }


def main() -> int:
    if not CORPUS.exists():
        print(f"missing {CORPUS}; run scrape_transcripts.py first", file=sys.stderr)
        return 1

    RED_DIR.mkdir(parents=True, exist_ok=True)

    totals = {"turns_dropped": 0, "lines_dropped": 0, "name_subs": 0, "in_chars": 0, "out_chars": 0}
    per_file: list[tuple[str, dict[str, int]]] = []

    for src in sorted(RAW_DIR.glob("transcript_*.txt")):
        text = src.read_text(encoding="utf-8")
        redacted, stats = redact(text)
        (RED_DIR / src.name).write_text(redacted, encoding="utf-8")
        per_file.append((src.name, stats))
        for k in totals:
            totals[k] += stats[k]

    full = CORPUS.read_text(encoding="utf-8")
    full_redacted, full_stats = redact(full)
    CORPUS_RED.write_text(full_redacted, encoding="utf-8")

    leftover = len(re.findall(r"powell", full_redacted, re.IGNORECASE))
    ratio = len(full_redacted) / len(full)

    print(f"redacted {len(per_file)} files", file=sys.stderr)
    print(
        f"  per-file totals: {totals['turns_dropped']} Powell turns dropped, "
        f"{totals['lines_dropped']} lines dropped, {totals['name_subs']} name subs",
        file=sys.stderr,
    )
    print(
        f"  corpus.txt: {full_stats['turns_dropped']} turns, "
        f"{full_stats['lines_dropped']} lines, {full_stats['name_subs']} name subs",
        file=sys.stderr,
    )
    print(
        f"  size: {full_stats['in_chars']:,} -> {full_stats['out_chars']:,} chars "
        f"(ratio {ratio:.3f})",
        file=sys.stderr,
    )
    print(f"  leftover 'powell' (case-insensitive) in output: {leftover}", file=sys.stderr)

    sample_raw = (RAW_DIR / SAMPLE_FILE).read_text(encoding="utf-8").splitlines()[:80]
    sample_red = (RED_DIR / SAMPLE_FILE).read_text(encoding="utf-8").splitlines()[:80]
    SAMPLE.write_text(
        "===== RAW (first 80 lines of " + SAMPLE_FILE + ") =====\n"
        + "\n".join(sample_raw)
        + "\n\n===== REDACTED (first 80 lines) =====\n"
        + "\n".join(sample_red)
        + "\n",
        encoding="utf-8",
    )
    print(f"  diff sample at {SAMPLE}", file=sys.stderr)

    if leftover != 0:
        print(f"\nFAIL: {leftover} 'Powell' tokens remain in corpus_redacted.txt", file=sys.stderr)
        return 1
    print(f"\nwrote {CORPUS_RED} ({CORPUS_RED.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
