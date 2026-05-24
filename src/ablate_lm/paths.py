"""Single source of truth for filesystem locations.

Everything in the pipeline reads/writes paths defined here. Stage outputs are
all under `outputs/`; code lives under `src/ablate_lm/`; configs under `configs/`.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

NANOGPT = ROOT / "nanoGPT"
CONFIGS = ROOT / "configs"

OUTPUTS = ROOT / "outputs"

# corpus / data
CORPUS_DIR = OUTPUTS / "corpus"
CORPUS = CORPUS_DIR / "corpus.txt"
CORPUS_REDACTED = CORPUS_DIR / "corpus_redacted.txt"
RAW_DIR = CORPUS_DIR / "raw"
REDACTED_DIR = CORPUS_DIR / "redacted"
PDF_DIR = CORPUS_DIR / "raw_pdf"
MINUTES_DIR = CORPUS_DIR / "minutes"
REDACTION_SAMPLE = CORPUS_DIR / "redaction_sample.txt"

# tokens
TOKENS_DIR = OUTPUTS / "tokens"
TOKENS_FULL = TOKENS_DIR / "full"
TOKENS_REDACTED = TOKENS_DIR / "redacted"

# models
MODELS_DIR = OUTPUTS / "models"
MODELS_FULL = MODELS_DIR / "full"
MODELS_REDACTED = MODELS_DIR / "redacted"
CKPT_FULL = MODELS_FULL / "ckpt.pt"
CKPT_REDACTED = MODELS_REDACTED / "ckpt.pt"

# results
RESULTS_DIR = OUTPUTS / "results"
HOLDOUT_TURNS = RESULTS_DIR / "holdout_turns.csv"
HOLDOUT_SCORED = RESULTS_DIR / "holdout_scored.csv"
MINUTES_SCORED = RESULTS_DIR / "minutes_scored.csv"
RESULTS_MD = RESULTS_DIR / "results.md"
COMPARISON_MD = RESULTS_DIR / "comparison.md"
TOP_MD = RESULTS_DIR / "top20_chunks.md"
TOP_RAW_MD = RESULTS_DIR / "top20_chunks_unfiltered.md"
TOP_NONAME_MD = RESULTS_DIR / "top20_chunks_no_name.md"

# figures
FIGURES_DIR = OUTPUTS / "figures"
ROC_PNG = FIGURES_DIR / "roc.png"
HIST_PNG = FIGURES_DIR / "scores_hist.png"
MEETING_SCORES_PNG = FIGURES_DIR / "meeting_scores.png"


def ensure_dirs() -> None:
    for d in (
        CORPUS_DIR, RAW_DIR, REDACTED_DIR, PDF_DIR, MINUTES_DIR,
        TOKENS_FULL, TOKENS_REDACTED,
        MODELS_FULL, MODELS_REDACTED,
        RESULTS_DIR, FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
