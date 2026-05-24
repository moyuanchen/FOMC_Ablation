"""End-to-end pipeline orchestrator.

Usage:
    python -m ablate_lm.run scrape          # download + clean transcripts → outputs/corpus/
    python -m ablate_lm.run redact          # apply configs/<target>.yaml → corpus_redacted.txt
    python -m ablate_lm.run tokenize        # GPT-2 BPE → outputs/tokens/{full,redacted}/
    python -m ablate_lm.run train           # train both models (~5h on MPS)
    python -m ablate_lm.run score           # score held-out turns → holdout_scored.csv
    python -m ablate_lm.run report          # AUC + ROC + histogram from holdout_scored.csv
    python -m ablate_lm.run sample          # free-form side-by-side completions
    python -m ablate_lm.run all             # all of the above in order, skip if outputs exist

    --force                                 # don't skip when outputs already exist
    --config configs/<target>.yaml          # redaction target (default: configs/powell.yaml)
"""

from __future__ import annotations

import argparse
import sys

from ablate_lm import paths
from ablate_lm.paths import (
    CONFIGS, CORPUS, CORPUS_REDACTED, TOKENS_FULL, TOKENS_REDACTED,
    CKPT_FULL, CKPT_REDACTED, HOLDOUT_TURNS, HOLDOUT_SCORED,
    ROC_PNG, COMPARISON_MD,
)


def _exists(*paths_):
    return all(p.exists() for p in paths_)


def stage_scrape(args):
    if not args.force and _exists(CORPUS):
        print(f"[scrape] skip — {CORPUS} exists")
        return
    from ablate_lm.data import scrape
    scrape.main([])


def stage_redact(args):
    if not args.force and _exists(CORPUS_REDACTED):
        print(f"[redact] skip — {CORPUS_REDACTED} exists")
        return
    from ablate_lm.data import redact
    redact.main(["--config", args.config])


def stage_tokenize(args):
    if not args.force and _exists(TOKENS_FULL / "train.bin", TOKENS_REDACTED / "train.bin"):
        print(f"[tokenize] skip — token bins exist")
        return
    from ablate_lm.data import tokenize
    tokenize.main([])


def stage_train(args):
    if not args.force and _exists(CKPT_FULL, CKPT_REDACTED):
        print(f"[train] skip — checkpoints exist")
        return
    from ablate_lm.train import train as trainer
    if not CKPT_FULL.exists() or args.force:
        trainer.main(["--config", str(CONFIGS / "train_full.yaml"), "--run", "full"])
    if not CKPT_REDACTED.exists() or args.force:
        trainer.main(["--config", str(CONFIGS / "train_redacted.yaml"), "--run", "redacted"])


def stage_score(args):
    if not args.force and _exists(HOLDOUT_SCORED):
        print(f"[score] skip — {HOLDOUT_SCORED} exists")
        return
    if not HOLDOUT_TURNS.exists() or args.force:
        from ablate_lm.eval import build_holdout
        build_holdout.main()
    from ablate_lm.eval import run_scoring
    run_scoring.main()


def stage_report(args):
    if not HOLDOUT_SCORED.exists():
        print(f"[report] ERROR — need {HOLDOUT_SCORED}; run `score` first", file=sys.stderr)
        sys.exit(1)
    from ablate_lm.eval import evaluate
    evaluate.main()


def stage_sample(args):
    if not args.force and _exists(COMPARISON_MD):
        print(f"[sample] skip — {COMPARISON_MD} exists")
        return
    from ablate_lm.eval import compare
    compare.main([str(CONFIGS / "prompts.txt")])


STAGES = {
    "scrape": stage_scrape,
    "redact": stage_redact,
    "tokenize": stage_tokenize,
    "train": stage_train,
    "score": stage_score,
    "report": stage_report,
    "sample": stage_sample,
}


def stage_all(args):
    for name in ("scrape", "redact", "tokenize", "train", "score", "report", "sample"):
        print(f"\n=== {name} ===")
        STAGES[name](args)


def main(argv=None):
    paths.ensure_dirs()
    ap = argparse.ArgumentParser(description="ablate-lm pipeline runner")
    ap.add_argument("stage", choices=list(STAGES) + ["all"])
    ap.add_argument("--force", action="store_true",
                    help="don't skip stages whose outputs already exist")
    ap.add_argument("--config", default=str(CONFIGS / "powell.yaml"),
                    help="redaction target config (default: configs/powell.yaml)")
    args = ap.parse_args(argv)

    if args.stage == "all":
        stage_all(args)
    else:
        STAGES[args.stage](args)


if __name__ == "__main__":
    main()
