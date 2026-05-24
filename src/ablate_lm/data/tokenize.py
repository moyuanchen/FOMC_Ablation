"""Tokenize corpus.txt + corpus_redacted.txt into nanoGPT-style train.bin/val.bin.

Replaces the four near-identical prepare.py copies under nanoGPT/data/fomc_*/
with one config-driven script.

90/10 train/val split (head/tail), GPT-2 BPE, uint16 binary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tiktoken

from ablate_lm.paths import (
    CORPUS, CORPUS_REDACTED, TOKENS_FULL, TOKENS_REDACTED,
)


def tokenize_one(source: Path, out_dir: Path, val_ratio: float = 0.1):
    print(f"tokenizing {source} -> {out_dir}/")
    data = source.read_text(encoding="utf-8")
    n = len(data)
    split = int(n * (1 - val_ratio))
    train_data = data[:split]
    val_data = data[split:]

    enc = tiktoken.get_encoding("gpt2")
    train_ids = enc.encode_ordinary(train_data)
    val_ids = enc.encode_ordinary(val_data)
    print(f"  train: {len(train_ids):,} tokens")
    print(f"  val:   {len(val_ids):,} tokens")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.array(train_ids, dtype=np.uint16).tofile(out_dir / "train.bin")
    np.array(val_ids, dtype=np.uint16).tofile(out_dir / "val.bin")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("full", "redacted", "both"), default="both")
    args = ap.parse_args(argv)

    if args.only in ("full", "both"):
        tokenize_one(CORPUS, TOKENS_FULL)
    if args.only in ("redacted", "both"):
        tokenize_one(CORPUS_REDACTED, TOKENS_REDACTED)


if __name__ == "__main__":
    main()
