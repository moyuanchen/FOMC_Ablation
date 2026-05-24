# Powell-ablation likelihood-ratio classifier — results

Score for any passage `p`:

```
score(p)  =  mean_logprob_A(p)  −  mean_logprob_B(p)
```

`A` = nanoGPT trained on full Powell-era FOMC transcripts (Jan 2018 – Dec 2020).
`B` = same architecture, same data, but with every Powell speaker turn dropped
and every Powell name mention substituted with `[REDACTED]`.

A higher score means `p` looks more Powell-like under the LR test.

## Phase 1 — validation on held-out turns

**Source.** All 401 speaker turns from FOMC meetings **2020-11-05** and
**2020-12-16**. These two meetings sit entirely inside the last 10% of
`corpus.txt` (split at char 8,138,130), i.e., the val.bin region — no gradient
ever flowed through them during training. Powell turns in this region were also
fully removed from Model B's training (both train and val splits), so they are
doubly held-out for Model B.

**Counts:** 164 Powell turns, 237 non-Powell turns (35 distinct speakers).

**Headline metric: AUC = 0.9554.**

| metric | value |
|---|---|
| AUC | **0.9554** |
| best-F1 threshold | +0.59 |
| best F1 | 0.937 |
| confusion at best-F1 | TP 148 / FN 16 / FP 4 / TN 233 |
| precision @ best-F1 | 0.974 |
| recall @ best-F1 | 0.902 |

**Per-speaker mean score** (descending; full list in `evaluate.py` stdout):

| speaker | n | mean score |
|---|---:|---:|
| **CHAIR POWELL** | **164** | **+1.507** |
| MR. EVANS | 18 | +0.326 |
| MR. CLARIDA | 13 | +0.239 |
| MR. BULLARD | 9 | +0.200 |
| MS. BRAINARD | 12 | +0.151 |
| MR. KAPLAN | 13 | +0.144 |
| VICE CHAIR WILLIAMS | 8 | +0.130 |
| … other non-Powell speakers | … | +0.07 … −0.18 |

Powell sits in a separate regime: every other speaker's mean is below the
F1-optimal threshold (+0.59), and Powell's mean is **4.6×** the next-highest
speaker's. Plots: `roc.png`, `scores_hist.png`, `sanity_check.png`.

Interpretation: the classifier reliably picks Powell out from other FOMC
speakers on held-out data. Phase 2 (apply to anonymized minutes) is justified.

## Phase 2 — application to anonymized FOMC minutes

**Corpus.** 66 FOMC minutes, **2018-01-31 → 2026-03-18**, scraped from
federalreserve.gov (`data/minutes/minutes_YYYYMMDD.txt`).

**Method.** Tokenize each meeting with the GPT-2 BPE. Slide a window of
256 tokens (= block_size) with stride 128. Score each window under both
models. **5,445 chunks total.**

### What the top-scoring chunks actually contain

The minutes are *anonymized* — they don't directly quote any one participant.
The biggest A−B signal in this corpus therefore turns out to be **name
redaction**, not speech style:

1. **`top20_chunks_unfiltered.md`** — top-20 over all chunks. Every entry is a
   slice of the attendance roster ("Jerome H. Powell, Chair / John C. Williams,
   Vice Chair / Thomas I. Barkin, Michael S. Barr, …"). Scores +3.7 to +4.6.
   Powell's name was redacted in Model B's corpus; rosters are name-dense; B
   assigns very low probability to "Jerome", "Powell", and the names that
   surround them in the broken local context.

2. **`top20_chunks.md`** — top-20 with attendance preamble and roster-like
   passages filtered out. The winners are the **"voting for this action"** and
   **"the Board of Governors voted unanimously"** passages that name Powell
   explicitly (and the closing-of-meeting / Attendance-list edges). Scores +1.3
   to +2.0.

3. **`top20_chunks_no_name.md`** — top-20 among policy chunks that don't
   contain the literal string "Powell" / "Jerome H. Powell" / "Chair Powell" /
   "Chairman Powell". Still dominated by voting blocks: the chunk window
   happens to start *after* Powell's name in an alphabetical voting list, so
   the name is absent from the chunk but the redaction footprint is still in
   the surrounding context. Scores +0.9 to +1.3.

This is an honest negative result on the "find Powell-like prose in minutes"
framing: minutes are anonymized enough that there isn't much paraphrased-Powell
content to discover. What survives the LR test is overwhelmingly the **name
redaction artifact**, not a style fingerprint.

### Per-meeting trend over time

`meeting_scores.png` plots the mean policy-chunk score per meeting,
2018-01 → 2026-03.

- Mean score stays in a tight band (≈ +0.15 to +0.22) across the entire 8-year
  span — flat to gently rising.
- ±1 SD across chunks grows visibly from 2024 onward (band widens from ±0.15 to
  ±0.30): a few high-score chunks (the voting blocks) appear in every recent
  meeting because the voting-list format is consistent.
- No discontinuity at the training-window edge (2020-12-16). Both models
  degrade similarly on post-2020 OOD text, so their *difference* stays
  comparable.
- Powell was Chair across the whole window, so this plot mostly reflects
  per-meeting variation in how often the minutes name him (voting blocks +
  attendance) rather than a regime change in style.

## Phase 3 — caveats

- **Small held-out set, single Chair.** Phase 1 evaluates on 401 turns from
  two meetings — large enough for a clean AUC but it's the same speaker
  population the models were trained against. We're not testing
  generalization to *unseen* Powell content; we're testing whether Model A
  retains a recognizable trace of him that Model B does not. It does.
- **Memorization.** Both models overfit substantially by iter 5000 (train
  loss ≈ 2.4, val loss ≈ 3.5). The classifier may be partially keyed on
  memorized phrasings rather than learned style. This is acceptable for a
  demo of the ablation but a real attribution system would need a larger
  corpus and less-overfit models.
- **Minutes vs. transcripts mismatch.** The redaction operated on transcript
  speech turns. Minutes are anonymized prose written by Fed staff in a uniform
  voice — there is very little speech-style content for the classifier to find.
  The "Powell-likeness" signal in minutes is therefore dominated by name
  redaction (voting/attendance) rather than style transfer.
- **v2 checkpoints.** Used `out-fomc-full-v2/ckpt.pt` (best-val iter 4750) and
  `out-fomc-redacted-v2/ckpt.pt` (best-val iter 4500) — same architecture and
  data prep as v1, trained to 5000 iters with cleaner page-artifact stripping.

## Files

```
classify/
  build_holdout.py           # parse held-out meetings into turn records
  holdout_turns.csv          # 401 labeled turns
  score.py                   # model loader + sliding-window log-prob scorer
  sanity_check.py            # phase-1c spot check (10 longest turns)
  sanity_plot.py             # phase-1c histogram
  sanity_check.png
  run_scoring.py             # phase-1d: score every held-out turn
  holdout_scored.csv         # 401 turns with logp_A, logp_B, score
  evaluate.py                # phase-1e: AUC, ROC, hist, per-speaker, confusion
  roc.png
  scores_hist.png
  scrape_minutes.py          # phase-2a: fetch 66 minutes from federalreserve.gov
  score_minutes.py           # phase-2b: chunk + score every meeting
  analyze_minutes.py         # phase-2c + filtering + top-20s + time plot
  meeting_scores.png
  top20_chunks_unfiltered.md
  top20_chunks.md
  top20_chunks_no_name.md
  results.md                 # this file

data/
  minutes/minutes_YYYYMMDD.txt   # 66 scraped minutes
  minutes_scored.csv             # 5,445 chunks with scores
```
