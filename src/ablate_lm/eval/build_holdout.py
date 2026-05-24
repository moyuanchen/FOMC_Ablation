"""Parse held-out FOMC transcripts into per-turn records.

Held-out = meetings 2020-11-05 and 2020-12-16. These fall entirely in the
last 10% of corpus.txt (split at char 8,138,130) which became val.bin during
training, so no gradient updates touched them. For Model B's redacted corpus,
all Powell turns were dropped before training in either split — so Powell
turns are doubly held out for Model B.

Output: outputs/results/holdout_turns.csv with columns:
  meeting, speaker, is_powell, n_chars, text
"""

from __future__ import annotations

import csv
import re

from ablate_lm.paths import RAW_DIR, HOLDOUT_TURNS, RESULTS_DIR

HELDOUT_MEETINGS = ["2020-11-05", "2020-12-16"]

POWELL_PREFIX = re.compile(r"^(?:CHAIR(?:MAN)?\s+POWELL|MR\.\s+POWELL)\.\s")
ANY_SPEAKER = re.compile(
    r"^(?:CHAIR(?:MAN)?|VICE\s+CHAIR(?:MAN)?|MR\.|MS\.|MRS\.|GOVERNOR|PRESIDENT|UNIDENTIFIED\s+SPEAKER)\s+([A-Z][A-Z\s\.]*?)\.\s"
)


def parse_turns(text: str):
    turns = []
    cur_speaker = None
    cur_is_powell = False
    cur_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        m = ANY_SPEAKER.match(line)
        if m:
            if cur_speaker is not None:
                turns.append((cur_speaker, cur_is_powell, "".join(cur_lines)))
            prefix = m.group(0)
            cur_speaker = prefix[: prefix.rfind(".")].strip()
            cur_is_powell = bool(POWELL_PREFIX.match(line))
            cur_lines = [line[len(prefix):]]
        else:
            if cur_speaker is not None:
                cur_lines.append(line)
    if cur_speaker is not None:
        turns.append((cur_speaker, cur_is_powell, "".join(cur_lines)))
    return turns


def main():
    rows = []
    for meeting in HELDOUT_MEETINGS:
        ymd = meeting.replace("-", "")
        p = RAW_DIR / f"transcript_{ymd}.txt"
        text = p.read_text("utf-8")
        turns = parse_turns(text)
        for speaker, is_powell, body in turns:
            body = body.strip()
            if not body:
                continue
            rows.append({
                "meeting": meeting,
                "speaker": speaker,
                "is_powell": int(is_powell),
                "n_chars": len(body),
                "text": body,
            })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with HOLDOUT_TURNS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["meeting", "speaker", "is_powell", "n_chars", "text"])
        w.writeheader()
        w.writerows(rows)

    n_powell = sum(r["is_powell"] for r in rows)
    n_other = len(rows) - n_powell
    print(f"wrote {HOLDOUT_TURNS} ({len(rows)} turns)")
    print(f"  Powell turns:     {n_powell}")
    print(f"  non-Powell turns: {n_other}")


if __name__ == "__main__":
    main()
