# Project: powell-ablation-gpt

> **Current state:** v1 + v2 pipelines complete. Demo-ready outputs at `comparison_v2.md`. Running status / open items tracked in `progress.md`.

## Goal
Train two small GPT models on FOMC **meeting transcripts** from Powell's early chairmanship (Jan 2018 – Dec 2020, 24 meetings, 9.3 MB / ~2.3M GPT-2 tokens).
Model A: trained on the raw corpus.
Model B: trained on the same corpus with Powell speaker attributions and name mentions replaced by `[REDACTED]`.
Compare same-prompt completions side-by-side.

## Deadline
Friday May 15, 4:30pm. Demo at PyData London meetup.

## Constraints
- Must be runnable from scratch in <2 hours on Apple Silicon (MPS, MacBook M-series via PyTorch MPS backend)
- Cherry-picked samples are fine, label them as such
- Don't over-engineer — this is a demo, not a paper

## Out of scope
- Distributed training
- Anything beyond nanoGPT-scale (10-30M params max)
- Web UI, hosting, deployment

## Corpus choice: transcripts, not minutes
First cut used FOMC **minutes** (2018-03 to 2026-03, 65 meetings, 3.7 MB). Abandoned because minutes are deliberately anonymized — speakers are "participants" / "members" / "a few" / "several". Across 8 years there was exactly **one** prose mention of Powell ("Chair Powell's February 28 statement…"), plus the formulaic Attendance roster. Nothing meaningful to ablate.

FOMC transcripts (5-year release lag, so 2018-2020 available as of 2026-05) are verbatim with speaker prefixes. Powell appears ~2,100 times as a named speaker:

| Variant | Count in corpus |
|---|---|
| `CHAIR POWELL.` | 1432 |
| `CHAIRMAN POWELL.` | 628 |
| `MR. POWELL.` | 20 (pre-Chair, Jan 2018) |
| `Jerome H. Powell` | 24 (attendance roster) |
| bare `Powell` (prose, possessives, etc.) | 274 |

The Chairman→Chair style switch happened during Powell's tenure — both forms must be redacted.

**Coverage gap to label in demo:** transcripts only cover 2018-2020 (pre-pandemic + first pandemic year). Powell's later years are not in the training data.

## Design decisions
- **Tokenizer:** BPE (tiktoken / GPT-2).
- **Redaction strategy (two-pass, applied to corpus.txt + per-meeting files):**
  1. **Drop Powell speaker turns entirely.** Line-by-line state machine: enter redact-mode on `^(CHAIR(MAN)? POWELL|MR. POWELL).`, exit on any other speaker prefix, drop continuation lines in between. No placeholder — turns vanish.
  2. **Replace remaining name mentions** with `[REDACTED]` (order: `Jerome H. Powell` → `Chairman Powell` → `Chair Powell` → `Mr. Powell` → bare `\bPowell\b`). Catches attendance rosters, possessives, cross-speaker references like "Thank you, Chair Powell".
  - **Result:** corpus shrinks from 9.25 MB → 8.52 MB (Powell speech was ~8% of corpus, more than estimated). 1,983 turns dropped, 251 name subs, zero `Powell` tokens remain.
- **Model size:** nanoGPT defaults — 6 layers, 384 dim, 6 heads, context 256. Reports as **29.94M params** (not ~10M as initially guessed) because the GPT-2 BPE vocab of 50257 makes the token embedding alone 19M params; transformer blocks are 11M. Don't deviate without a reason.
- **Demo prompts:** since Model B has never seen Powell speaker prefixes, prompts using `CHAIR POWELL.` are out-of-distribution for it. Better prompts: feed both models the same mid-meeting context (e.g. another speaker yielding the floor) and observe completions — Model A may produce a Powell turn, Model B will pick a different speaker.

## Repo layout
```
scrape_transcripts.py            # PDF download + pdftotext extract → data/corpus.txt
redact_corpus.py                 # two-pass redactor → data/corpus_redacted.txt
data/raw_pdf/                    # cached transcript PDFs (24 files)
data/raw/                        # per-meeting extracted text
data/redacted/                   # per-meeting redacted text (mirrors raw/)
data/corpus.txt                  # 9.25 MB — Model A training corpus
data/corpus_redacted.txt         # 8.52 MB — Model B training corpus
data/redaction_sample.txt        # before/after spot-check for one meeting
nanoGPT/                         # vendored karpathy/nanoGPT (shallow clone)
nanoGPT/data/fomc_full/          # train.bin/val.bin tokenized from corpus.txt (2.08M tokens)
nanoGPT/data/fomc_redacted/      # train.bin/val.bin tokenized from corpus_redacted.txt (1.90M)
nanoGPT/config/train_full.py     # Model A config (dataset='fomc_full')
nanoGPT/config/train_redacted.py # Model B config (dataset='fomc_redacted')
```

## Training environment
- conda env: `powell` (Python 3.11). `torch 2.12 + MPS`, `tiktoken 0.12`, `numpy 2.4`, `tqdm`.
- Run training from inside `nanoGPT/`:
  ```
  /Users/mike/anaconda3/envs/powell/bin/python train.py config/train_full.py
  /Users/mike/anaconda3/envs/powell/bin/python train.py config/train_redacted.py
  ```
- Both configs override `device='mps'`, `compile=False`, `dtype='float32'` (CUDA defaults in `train.py` don't apply).
- Same `torch.manual_seed(1337)` in nanoGPT — both runs are identically seeded, so comparison is apples-to-apples.
- **`train.py` is patched** (~6 line diff around the checkpoint-save block) to save a numbered `ckpt_iter{NNNNN}.pt` snapshot at every eval interval in addition to the best-val `ckpt.pt`. This is the only modification to vendored nanoGPT code.
- **Observed training time:** ~3.5h Model A + ~1.5h Model B = ~5h total on MPS. The "<2h from scratch" constraint in this CLAUDE.md is aspirational — actual wall time depends heavily on whether the machine is doing other work (per-iter time varied 0.9s–16s in the logs). For a strict 2h budget, either drop `max_iters` to 800 (val loss ≈ 4.0, still functional) or ensure the machine is idle.

## Training artifacts (after step 3)
- `nanoGPT/out-fomc-full/ckpt.pt` — Model A best-val checkpoint
- `nanoGPT/out-fomc-full/ckpt_iter{00250..02000}.pt` — 8 snapshots
- `nanoGPT/out-fomc-redacted/ckpt.pt` — Model B best-val checkpoint
- `nanoGPT/out-fomc-redacted/ckpt_iter{00250..02000}.pt` — 8 snapshots

## v2 training (cleaned corpus + 5000 iters)
v1 models hallucinated transcript page artifacts ("July 30-31, 2019", "97 of 292") in completions, and val loss was still decreasing at iter 2000. v2 fixes both.

**Corpus cleanup added to `scrape_transcripts.py` `clean()`:**
- `_DATE_HEADER_RE` strips page-header date lines including cross-month variants (`March 20–21, 2018`, `July 31–August 1, 2018`, `January 30, 2019`).
- `_PAGE_OF_RE` strips `N of M` page markers.
- Together: ~7,500 artifact lines removed across 24 transcripts (~3% corpus reduction).
- **Note:** the v2 trained models on disk were trained against an *intermediate* version of this cleanup where 377 cross-month date headers from the April 30–May 1, 2019 and July 31–August 1, 2018 meetings still leaked through. They occasionally hallucinate those two dates. The regex is now patched; a future re-train would eliminate this. Acceptable for the demo.

**v2 training config diffs:** `max_iters=5000`, `lr_decay_iters=5000`. Everything else identical to v1.

**v2 results (best-val checkpoint):**

| | Model A v2 (full) | Model B v2 (redacted) |
|---|---|---|
| Best val loss | 3.519 @ iter 4750 | 3.642 @ iter 4500 |
| Train loss at iter 5000 | 2.414 | 2.417 |
| Tokens trained on | 1.83M | 1.67M |

Both models clearly overfitting by iter 5000 (train ≪ val) — desired regime for a memorization demo. v2 outputs are noticeably more coherent than v1. Best v2 demo result: in `comparison_v2.md` Prompt 2, Model A's completion organically produces a `CHAIR POWELL.` speaker turn while Model B's does not — visually clean ablation.

**v2 file layout (in addition to v1):**
```
nanoGPT/data/fomc_full_v2/{train,val}.bin
nanoGPT/data/fomc_redacted_v2/{train,val}.bin
nanoGPT/config/train_full_v2.py
nanoGPT/config/train_redacted_v2.py
nanoGPT/out-fomc-full-v2/             # 21 ckpts, ~7.2 GB
nanoGPT/out-fomc-redacted-v2/         # 21 ckpts, ~7.2 GB
comparison_v2.md                      # v2 side-by-side, generated by compare.py
```

**Run v2 comparison:**
```
python compare.py prompts.txt \
    --full-dir nanoGPT/out-fomc-full-v2 \
    --redacted-dir nanoGPT/out-fomc-redacted-v2 \
    -o comparison_v2.md
```
- `nanoGPT/out-fomc-*/train.log` — full stdout from each run
- Combined disk: ~6.2 GB (344 MB × 18 ckpt files). Each ckpt includes model + optimizer state.
