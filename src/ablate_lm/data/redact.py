"""Build the ablated corpus from a YAML target config.

Two passes:
  1. Drop every speaker turn where the target is the active speaker
     (turn lines starting with one of the target's `speaker_patterns`
     until the next speaker prefix).
  2. Replace all remaining target name mentions with `[REDACTED]`.

The target is fully described by `configs/<target>.yaml`:

    speaker_patterns:
      - "CHAIR(?:MAN)? POWELL"
      - "MR\\. POWELL"
    name_patterns:
      - "Jerome H\\.?\\s*Powell"
      - "Chair(?:man)? Powell"
      - "Mr\\.\\s+Powell"
      - "\\bPowell\\b"

The name_patterns are applied IN ORDER — put longer/more specific patterns
first so they win over the bare-surname fallback.

Inputs:
    outputs/corpus/raw/transcript_*.txt   (per-meeting)
    outputs/corpus/corpus.txt             (full corpus)

Outputs:
    outputs/corpus/redacted/transcript_*.txt
    outputs/corpus/corpus_redacted.txt
    outputs/corpus/redaction_sample.txt
"""

from __future__ import annotations

import argparse
import re
import sys

import yaml

from ablate_lm.paths import (
    CONFIGS, RAW_DIR, REDACTED_DIR, CORPUS, CORPUS_REDACTED, REDACTION_SAMPLE,
)

ANY_SPEAKER = re.compile(
    r"^(?:CHAIR(?:MAN)?|VICE\s+CHAIR(?:MAN)?|MR\.|MS\.|MRS\.|GOVERNOR|PRESIDENT|UNIDENTIFIED\s+SPEAKER)"
    r"\s+[A-Z][A-Z\s\.]*?\.\s"
)


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    target_prefix = re.compile(
        r"^(?:" + "|".join(cfg["speaker_patterns"]) + r")\.\s"
    )
    name_subs = [(re.compile(p), "[REDACTED]") for p in cfg["name_patterns"]]
    return target_prefix, name_subs, cfg


def drop_target_turns(text, target_prefix):
    in_target = False
    out = []
    dropped_turns = 0
    dropped_lines = 0
    for line in text.splitlines(keepends=True):
        if target_prefix.match(line):
            if not in_target:
                dropped_turns += 1
            in_target = True
            dropped_lines += 1
            continue
        if ANY_SPEAKER.match(line):
            in_target = False
            out.append(line)
            continue
        if in_target:
            dropped_lines += 1
            continue
        out.append(line)
    return "".join(out), dropped_turns, dropped_lines


def replace_names(text, name_subs):
    total = 0
    for pat, repl in name_subs:
        text, n = pat.subn(repl, text)
        total += n
    return text, total


def redact(text, target_prefix, name_subs):
    pass1, turns, lines = drop_target_turns(text, target_prefix)
    pass2, subs = replace_names(pass1, name_subs)
    return pass2, {
        "turns_dropped": turns, "lines_dropped": lines, "name_subs": subs,
        "in_chars": len(text), "out_chars": len(pass2),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIGS / "powell.yaml"),
                    help="redaction target YAML (default: configs/powell.yaml)")
    args = ap.parse_args(argv)

    if not CORPUS.exists():
        print(f"missing {CORPUS}; run `scrape` first", file=sys.stderr)
        return 1

    target_prefix, name_subs, cfg = load_config(args.config)
    print(f"using redaction config: {args.config}", file=sys.stderr)
    print(f"  speaker patterns: {cfg['speaker_patterns']}", file=sys.stderr)
    print(f"  name patterns:    {cfg['name_patterns']}", file=sys.stderr)

    REDACTED_DIR.mkdir(parents=True, exist_ok=True)

    totals = dict.fromkeys(["turns_dropped", "lines_dropped", "name_subs", "in_chars", "out_chars"], 0)
    per_file = []
    for src in sorted(RAW_DIR.glob("transcript_*.txt")):
        text = src.read_text(encoding="utf-8")
        redacted, stats = redact(text, target_prefix, name_subs)
        (REDACTED_DIR / src.name).write_text(redacted, encoding="utf-8")
        per_file.append((src.name, stats))
        for k in totals:
            totals[k] += stats[k]

    full = CORPUS.read_text(encoding="utf-8")
    full_redacted, full_stats = redact(full, target_prefix, name_subs)
    CORPUS_REDACTED.write_text(full_redacted, encoding="utf-8")

    ratio = len(full_redacted) / max(1, len(full))
    print(f"redacted {len(per_file)} files", file=sys.stderr)
    print(f"  totals: {totals['turns_dropped']} turns dropped, "
          f"{totals['lines_dropped']} lines dropped, {totals['name_subs']} name subs",
          file=sys.stderr)
    print(f"  corpus: {full_stats['in_chars']:,} -> {full_stats['out_chars']:,} chars "
          f"(ratio {ratio:.3f})", file=sys.stderr)

    if per_file:
        sample_name = per_file[0][0]
        sample_raw = (RAW_DIR / sample_name).read_text(encoding="utf-8").splitlines()[:80]
        sample_red = (REDACTED_DIR / sample_name).read_text(encoding="utf-8").splitlines()[:80]
        REDACTION_SAMPLE.write_text(
            f"===== RAW (first 80 lines of {sample_name}) =====\n"
            + "\n".join(sample_raw)
            + "\n\n===== REDACTED (first 80 lines) =====\n"
            + "\n".join(sample_red)
            + "\n",
            encoding="utf-8",
        )
        print(f"  diff sample at {REDACTION_SAMPLE}", file=sys.stderr)

    print(f"\nwrote {CORPUS_REDACTED} ({CORPUS_REDACTED.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
