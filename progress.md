# progress.md

Running status snapshot. Updated 2026-05-14. Demo: Fri 2026-05-15, 4:30pm.

## Done

- [x] **Scrape FOMC transcripts (2018–2020, 24 meetings).** `scrape_transcripts.py` → `data/corpus.txt` (9.12 MB cleaned).
- [x] **Powell-content redaction.** `redact_corpus.py` → `data/corpus_redacted.txt` (8.40 MB). Drops 1,983 Powell speaker turns + 251 name-mention subs.
- [x] **Page-artifact cleanup.** Strips date headers + "N of M" markers from corpus before tokenization. Regex covers same-month, cross-month, and single-day variants.
- [x] **Vendored nanoGPT, conda env `powell`** (Python 3.11 + torch 2.12 MPS + tiktoken 0.12).
- [x] **`train.py` patched** to write numbered `ckpt_iter{NNNNN}.pt` snapshots at every eval interval in addition to best-val `ckpt.pt`.
- [x] **v1 training** (2000 iters, dirty corpus). Models at `nanoGPT/out-fomc-{full,redacted}/`.
- [x] **v2 training** (5000 iters, cleaned corpus). Models at `nanoGPT/out-fomc-{full,redacted}-v2/`.
- [x] **Side-by-side sampler.** `compare.py prompts.txt -o comparison.md`. v1 output `comparison.md`, v2 output `comparison_v2.md`.

## Best results so far

v2 final val loss:
- Model A (full): **3.519** @ iter 4750
- Model B (redacted): **3.642** @ iter 4500

Both clearly overfitting (train ~2.4, val ~3.5) — the desired regime for a memorization-style demo.

**Strongest single demo result** (in `comparison_v2.md`, Prompt 2 — "Most participants viewed the risks to the outlook for economic activity as"):
- Model A's completion organically produces a `CHAIR POWELL. Thank you. President Harker. MR. HARKER. ...` speaker handoff mid-paragraph
- Model B's completion never names Powell

That's the cleanest single demonstration of the ablation working.

## Known limitations

1. **v2 models still hallucinate two date strings** — `April 30–May 1, 2019` and `July 31–August 1, 2018`. The cross-month-date regex wasn't quite right when v2 was tokenized, so ~377 of those page headers survived into training. The regex is now patched in `scrape_transcripts.py`; a v3 re-train would eliminate this (~5h training time).
2. **Iran-themed prompts** don't elicit Iran-specific content because Iran-war isn't in 2018–2020 training data. Both models default to 2018–2019 trade-war / tariff prose. Honest demo limitation — it tests geopolitical-risk *framing*, not knowledge.
3. **Training wall time is variable.** v1 took 5h, v2 took ~? — under load it's 3–4× idle time. Not a code issue.

## File map

```
scrape_transcripts.py            # PDF download + pdftotext extract → data/corpus.txt
redact_corpus.py                 # two-pass redactor → data/corpus_redacted.txt
compare.py                       # batch sampler, both models, markdown out
prompts.txt                      # 6 demo prompts (3 policy + 3 Iran-themed)
data/raw_pdf/                    # cached transcript PDFs (24)
data/raw/                        # cleaned per-meeting text
data/redacted/                   # cleaned + redacted per-meeting text
data/corpus.txt                  # Model A training corpus
data/corpus_redacted.txt         # Model B training corpus
data/redaction_sample.txt        # before/after diff for one meeting
nanoGPT/                         # vendored (only mod is checkpoint patch in train.py)
nanoGPT/data/fomc_full[_v2]/     # tokenized train.bin/val.bin
nanoGPT/data/fomc_redacted[_v2]/ # tokenized train.bin/val.bin
nanoGPT/config/train_*.py        # v1 + v2 configs
nanoGPT/out-fomc-{full,redacted}[-v2]/  # checkpoints (~21 GB combined)
comparison.md                    # v1 side-by-side
comparison_v2.md                 # v2 side-by-side ← use for demo
CLAUDE.md                        # design + architecture
progress.md                      # this file
```

## Possible next steps before Friday

In rough order of demo-value vs. time-cost:

1. **Pick 2–3 cherry-picked outputs from `comparison_v2.md` for slides.** Best candidate: Prompt 2 (Powell-turn generation by Model A vs none by Model B). The Iran prompts are middling.
2. **Tweak prompts and re-run `compare.py`** to find a couple more striking examples. The script takes ~30s. Try multiple seeds / temperatures (`--seed`, `--temperature`).
3. **Pick a mid-training intermediate checkpoint** to show progression: `python compare.py prompts.txt --iter 1000 -o comparison_iter1000.md` — could be a slide showing "at iter 1000 neither model has memorized Powell yet, but by iter 5000 Model A clearly has."
4. **v3 retrain** with the fixed cross-month date regex (~5h). Only worth it if the residual hallucinated dates would distract from the demo. They probably won't.
5. **Pre-render the chosen comparison snippets** to a single demo-ready markdown file or directly into slides.

## How to resume

- `cat progress.md` — what state we're in
- `cat CLAUDE.md` — architecture/design rationale
- `ls nanoGPT/out-fomc-full-v2/ckpt*.pt` — see checkpoints
- `head -200 comparison_v2.md` — eyeball the current side-by-side
- run the env: `source ~/anaconda3/etc/profile.d/conda.sh && conda activate powell`
