# ablate-lm

**A controlled-ablation interpretability experiment.** We trained two small
transformers on the same corpus — one full, one with every speaker turn and
name mention of a target person removed — and used the per-token log-likelihood
ratio between them as a measure of how much any passage "sounds like" that
target. The demo target is Jerome Powell on FOMC meeting transcripts
(Jan 2018 – Dec 2020); the pipeline is fully general (swap
`configs/powell.yaml` for any speaker).

## Result

**AUC = 0.9554** on 401 held-out FOMC speaker turns from two meetings that the
training run never touched (2020-11-05 and 2020-12-16; 164 Powell turns and
237 non-Powell turns from 35 other speakers).

![ROC curve](outputs/figures/roc.png)

Per-speaker mean score, sorted descending — Powell sits alone at the top, with
a mean **4.6×** the next-highest speaker's:

| speaker             |    n | mean(logp_A − logp_B) |
|---------------------|-----:|----------------------:|
| **CHAIR POWELL**    |  164 |             **+1.507** |
| MR. EVANS           |   18 |               +0.326 |
| MR. CLARIDA         |   13 |               +0.239 |
| MR. BULLARD         |    9 |               +0.200 |
| MS. BRAINARD        |   12 |               +0.151 |
| MR. KAPLAN          |   13 |               +0.144 |
| VICE CHAIR WILLIAMS |    8 |               +0.130 |
| … 28 other speakers |    … |       +0.07 to −0.18 |

Full results, including the F1-optimal threshold, confusion matrix, and the
score distribution histogram, are at
[`outputs/results/results.md`](outputs/results/results.md).

## Why this is interesting

Model B never sees the string "Powell" anywhere in its training data. We do
two things to ensure this: (1) every speaker turn whose prefix matches
`CHAIR(MAN)? POWELL.` or `MR. POWELL.` is dropped entirely from the corpus
before Model B is tokenized; (2) every remaining surface form of the name
(`Jerome H. Powell`, `Chair Powell`, `Chairman Powell`, `Mr. Powell`,
`\bPowell\b`) is replaced with the literal token `[REDACTED]`. Model B's view
of the world has no Powell content and no Powell label.

Despite this, Powell-authored passages are still distinguishable from other
speakers' at **AUC ≈ 0.955** using only the ratio of the two models'
likelihoods. The speaker's identity has not been erased — it is still
recoverable from features Model B never had a chance to learn: word choices,
sentence rhythms, topic priors, idiosyncratic phrasings. In other words,
speaker identity is encoded across many features rather than localized to the
name token, and removing the name does not remove the identity. The
ablation is a clean experimental analogue of the broader interpretability
question: when you delete a concept's surface form from training, what
survives?

## Method

Two identical nanoGPT models (6 layers, 384 hidden, 6 heads, context 256;
~30M params with the GPT-2 BPE vocabulary), same seed, same optimizer, same
5,000 iterations on Apple Silicon (MPS). The only difference between Model A
and Model B is the input corpus: A trains on `outputs/corpus/corpus.txt`
(9.25 MB, full transcripts); B trains on `outputs/corpus/corpus_redacted.txt`
(8.52 MB, after the two-pass redaction in `src/ablate_lm/data/redact.py`).
For evaluation, each held-out turn is encoded with GPT-2 BPE and scored under
both models in overlapping 256-token windows (stride 128); the per-token
log-probability is averaged to give `mean_logp_A` and `mean_logp_B`, and the
score for that turn is `mean_logp_A − mean_logp_B`. Higher score → more
target-like. Classification AUC is computed with
`sklearn.metrics.roc_auc_score`.

## Related work

The result is the empirical shadow of what the
[Anthropic interpretability work on superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
([*Toy Models of Superposition*](https://transformer-circuits.pub/2022/toy_model/index.html),
Elhage et al., 2022) predicts: a single human-meaningful concept — here, a
specific speaker's identity — is encoded across many features rather than
isolated to a single neuron or token. Surface-form ablation removes the
*label* but not the *features*. This is consistent with the broader
causal-ablation literature in mechanistic interpretability
(activation patching, attribution patching, etc.), and is methodologically
adjacent to influence-function and training-data-attribution work that asks
how specific training documents shape model behaviour — though here we use a
controlled training intervention rather than post-hoc attribution.

## Reproduce in one command

```sh
pip install -e .
python -m ablate_lm.run all
```

`run all` runs the full pipeline end-to-end: scrape FOMC transcripts → apply
the redaction config → tokenize → train both models (~5 hours on MPS) → score
held-out turns → render AUC + ROC + histogram → sample a side-by-side
comparison. Each stage skips if its outputs already exist; pass `--force` to
override.

The trained checkpoints (`outputs/models/{full,redacted}/ckpt.pt`, ~344 MB
each) are not in git — they exceed GitHub's 100 MB per-file limit. The
`train` stage produces them in ~5 hours on MPS. If you already have them
locally (or have downloaded them out-of-band), you can reproduce the
headline result in under a minute:

```sh
python -m ablate_lm.run report
```

Individual stages are also runnable directly:

```sh
python -m ablate_lm.run scrape       # outputs/corpus/{raw,raw_pdf}/, corpus.txt
python -m ablate_lm.run redact       # corpus_redacted.txt           (reads configs/powell.yaml)
python -m ablate_lm.run tokenize     # outputs/tokens/{full,redacted}/{train,val}.bin
python -m ablate_lm.run train        # outputs/models/{full,redacted}/ckpt.pt
python -m ablate_lm.run score        # outputs/results/holdout_scored.csv
python -m ablate_lm.run report       # AUC + ROC + histogram
python -m ablate_lm.run sample       # outputs/results/comparison.md
```

## Targeting someone other than Powell

The redaction step is config-driven. To ablate a different speaker, write a
new `configs/<name>.yaml`:

```yaml
speaker_patterns:
  - "CHAIR(?:MAN)?\\s+YELLEN"      # turn-level prefix(es) to drop
  - "MS\\.\\s+YELLEN"
name_patterns:                     # apply in order — longest first
  - "Janet L\\.\\s*Yellen"
  - "Chair(?:woman)? Yellen"
  - "Ms\\.\\s+Yellen"
  - "\\bYellen\\b"
```

Then `python -m ablate_lm.run all --config configs/yellen.yaml --force` (the
`--force` flag overrides the skip-if-exists check so the existing Powell
checkpoints don't shadow the new run).

## Repo layout

```
configs/                # YAML configs: target redaction + training hyperparams
src/ablate_lm/
  data/                 # scrape, redact, tokenize
  train/                # thin wrapper that invokes nanoGPT/train.py
  eval/                 # likelihood scoring, AUC/ROC, side-by-side sampler
  run.py                # CLI dispatcher: `python -m ablate_lm.run <stage>`
  paths.py              # single source of truth for output locations
nanoGPT/                # vendored upstream copy (pristine; no patches)
outputs/
  corpus/               # raw + cleaned + redacted text corpora
  tokens/               # train.bin/val.bin for both models
  models/               # ckpt.pt for full and redacted runs
  results/              # holdout_scored.csv, results.md, comparison.md
  figures/              # roc.png, scores_hist.png, meeting_scores.png
docs/                   # design notes, running status
```

## Caveats

1. **Small held-out set, single target.** AUC is computed on 401 turns from
   two meetings. It tests whether Model A retains a recognizable trace of
   Powell that Model B does not, not generalization to unseen Powell content.
2. **Memorization.** Both models overfit by iter 5,000
   (train ≈ 2.4, val ≈ 3.5) — desired for a memorization-style ablation
   demo, but the classifier is partially keyed on memorized phrasings.
3. **Minutes are an honest negative result.** Phase 2 applies the classifier
   to anonymized FOMC minutes 2018-01 → 2026-03. The dominant signal there
   is name-redaction footprints in attendance rosters and voting blocks,
   not paraphrased Powell style — minutes are anonymized enough that there
   isn't much speech-style content for the LR test to find. See
   `outputs/results/results.md` and `outputs/results/top20_chunks*.md`.
