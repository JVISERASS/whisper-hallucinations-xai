# Whisper says it twice: an XAI audit of its hallucinations

Where do Whisper's hallucinations come from? When the model writes text that is **not in the audio**, does that
text come from the audio or from the decoder's *prior*, the tokens it has already written? And can explanations tell
hallucinated words from real ones well enough to filter them out?

**Stakeholder:** a team that transcribes locally (medical visits, meetings) and checks the text. A word invented with
high confidence is the worst failure, and a duplicated paragraph is easy to miss.

[![Video: five test examples, with real and hallucinated words and the audio's weight under each word](media/video_poster.png)](media/whisper_hallucinations.mp4)

*[Video](media/whisper_hallucinations.mp4) (3 min, in Spanish, the language of the audio): five test clips. Each
real word is shown when Whisper places it in the audio; hallucinated words are in red. The bar under each word is how
much of it comes from the audio (its audio share).*

## Findings

Test set: 386 clips, with every threshold frozen on dev before test was opened.

- `whisper-large-v3` hallucinates when there are **≥ 10 s of noise or near-silence after the speech** (16 % of clips
  with 20 s of noise after). Of 87 events, 57 write the sentence again. The rest are generic sentences, loops ("la ley
  de la ley…") or split words that were mislabelled (7). `whisper-small` hallucinates less, almost always in a loop.
- **H1:** a hallucinated word comes almost entirely from the **text already written**. Its audio share is 0.07, against
  0.35 for the same word in the real copy. AUROC 0.99 [0.97, 0.99]; the token's log-prob reaches 0.70. After opening
  test (exploratory): without the loops, 0.97. Per event, the log-prob catches up (0.90 vs 0.91), so the audio share's
  advantage is **per word**.
- **H2:** with the threshold set on dev to flag ≤ 5 % of real words (5.3 % on test), the audio share finds 97 % of
  hallucinated words (log-prob: 24 %). But deleting flagged words one by one **raises** the WER (3.2 % → 6.8 %),
  because hallucinations are rare.
- **Edge rule.** The explanation says where to look: one contiguous stretch at the end. Flagging only that stretch
  gives recall 97 %, precision 82 %, 0.3 % of real words flagged, and WER 3.2 % → **1.9 %**. As a per-transcript alarm
  (after test): 83 % of events caught with 3 % false alarms.
- **VAD** (cut the gap and transcribe again): 5 hallucinated words left, all split words; WER 1.6 %. Whisper's official
  rule catches nothing.
- **The explanations corrected labels.** On dev, a "hallucination" with the audio share of a real word turned out to be
  the wrong copy (confirmed with timestamps). After opening test, "lapp" and "verbi" turned out to be split words
  ("Don Lapp").
- **Reliability.** Joint Integrated Gradients does not converge; audio-only IG fails completeness on hallucinated words;
  attention fails weight randomisation. That is why the headline number uses an exact two-player Shapley value.

**Phase 2** (run after opening test, on an L4 GPU in Colab):

- **Real repetition.** When a sentence really is said twice, Whisper skips the second reading in 62–80 % of cases.
  When it does write it, its audio share halves (0.19 vs 0.38) and the edge rule would delete it. A relative rule
  (compare each word with its first appearance) keeps it, but its recall falls to 88 % (90 % required). AUROC
  hallucinated vs real second reading: 0.89.
- **The trigger.** With speech only, Whisper stops (P(end of text) 0.99); after 20 s of noise, 0.39. Masking only the
  added audio makes it stop in 95 % of events: the non-speech audio keeps the transcript open, and the text supplies the
  content. The prediction that audio would dominate the stopping margin (Shapley) did not hold: the earlier text pushes
  it to continue.
- **Copy heads.** Some decoder heads attend to the twin word (head 25.18: 0.42 vs a median of 0.004). Ablating the
  best 5 removes 38 % of hallucinated words on dev (random heads: none) and 65 % on test, but events only fall from 83
  to 74: these heads lengthen the copy more than they start it. Criterion (≥ 50 % on dev): not met.
- **Robustness.** With a different "absent text" baseline, Spearman 0.77 and AUROC 0.94. Substitutions (misheard
  words) have the audio share of real words.
- **Other languages.** The hallucination rate ranges from 0.7 % (English) to 57 % (Galician). H1 and H2 replicate in
  French and Galician with the Spanish thresholds; in English (3 events) H2 does not.
- **Beam search and long-form.** With the official decoding (beam 5 + temperature fallback) Whisper hallucinates less
  (6 % vs 16 %) but still does. H1 replicates (0.99), H2 does not (log-prob rises to 79 % recall). In long-form audio
  with gaps, text appears in the 20 s gap in 31–34 % of sequences (0.5 s gap: 8–9 %).
- **Other sizes.** `large-v3-turbo` hallucinates at a similar rate (12 %) and H1 replicates (0.98), but the large-v3
  threshold flags 31 % of its real words, so the threshold has to be set per model. `medium` barely hallucinates
  (1 event).

## Contents

| File | What it is |
|------|------------|
| [`report/report.pdf`](report/report.pdf) | The report (6 pages) |
| [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) | A guided tour of the data, model, explanations and figures |
| [`media/whisper_hallucinations.mp4`](media/whisper_hallucinations.mp4) | The video above |

```
src/          reusable logic (labelling, ASR, augmentation, attribution, statistics, target selection)
scripts/      pipeline steps and the overnight chains that run them
tests/        pytest tests for labelling, augmentation, twin matching, analysis and the edge rule
figures/      report figures (PDF + PNG)
media/        video and its cover image
results/      outputs: only the small files the notebook reads are versioned (see below)
data/         audio is not versioned (scripts/download_data.sh); the processed transcripts the notebook reads are
```

## Run the notebook (no GPU, a few seconds)

The full pipeline takes about 4 h of GPU for dev and test and about 14 h for phase 2, so the repository includes the
small files that [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) reads (≈ 6 MB in total). With them, the
notebook runs from a fresh clone without downloading audio or running any model:

```bash
python -m venv .venv && .venv/bin/pip install pandas pyarrow matplotlib jupyter
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb   # or open it in Jupyter
```

| File | Produced by | Contents |
|------|-------------|----------|
| `data/processed/clips.parquet` | `build_dataset.py` | the 551 clips: sentence, split, noise type |
| `data/processed/{transcripts,words}_test[_large-v3].parquet` | `build_dataset.py label` | Whisper's test transcripts and per-word labels (small and large-v3) |
| `results/explanations/test_large-v3/tokens.parquet` | `run_explanations.py` | audio share and log-prob per explained token |
| `results/final/{test,exploratory_test}_large-v3.json` | `final_stats.py`, `post_test_exploratory.py` | H1/H2 tests and the analyses added after opening test |
| `results/sanity/dev_large-v3/cascading_randomization.parquet` | `sanity_checks.py` | map correlations under weight randomisation |
| `results/detector/eval_test_large-v3.csv` | `detector.py eval` | the before/after detector table |
| `results/vad/{transcripts,words}_test_large-v3.parquet` | `vad_baseline.py` | transcripts after Silero VAD |
| `results/phase2/analysis.json` | `phase2_analysis.py` | every phase 2 result |

The rest of `results/` (attribution maps, model caches, logs) is large and is regenerated by the pipeline below.
The text in these files is from FLEURS (CC-BY 4.0); no audio is redistributed.

## Reproduce everything

Requirements: a GPU with ≥ 12 GB (tested on an RTX 4070), Python 3.12, a Hugging Face account (`hf auth login`).

```bash
python -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt
scripts/download_data.sh && scripts/download_fleurs_train.sh     # FLEURS es_419 + ESC-50
.venv/bin/python -m pytest -q                                    # tests

# Data: selection (clean WER ≤ 10 %), expansion to 551 clips, 30/70 split by sentence id
.venv/bin/python scripts/build_dataset.py select
.venv/bin/python scripts/build_dataset.py expand

# Dev: labelling, Shapley, detector, VAD, explanations, sanity checks, figures (≈ 4 h on an RTX 4070)
scripts/overnight.sh && scripts/after_overnight.sh

# Test: opened ONCE, with code and thresholds frozen (refuses to run if the git tree is dirty)
scripts/run_test.sh
OPEN_TEST=1 .venv/bin/python scripts/post_test_exploratory.py --split test   # exploratory, after opening test
OPEN_TEST=1 .venv/bin/python scripts/report_numbers.py --confirm test
cd report && latexmk -pdf report.tex

# Phase 2: resumable GPU steps (≈ 14 h on an L4) and CPU analysis
scripts/download_fleurs_langs.sh                                 # FLEURS en_us, fr_fr, gl_es, ca_es
for s in verify f1 f2 f6 f5 f3 f4a f4b models; do OPEN_TEST=1 .venv/bin/python scripts/phase2_gpu.py $s; done
OPEN_TEST=1 .venv/bin/python scripts/phase2_analysis.py          # → results/phase2/analysis.json

# Video (optional; reuses the test results)
.venv/bin/python scripts/make_video.py                          # → results/video/
```

Global seed 1234 (1235 for the expansion to 551 clips). All sampling is deterministic.

## Methods in one line each

- **Hallucination label:** a word inserted with respect to the reference **over the added non-speech audio** (after
  the last anchored word when the audio comes after the speech). Misheard words are recognition errors, not
  hallucinations.
- **Audio share:** exact two-player Shapley value (audio, text) of the token's logit, with teacher forcing.
- **Where in the audio:** audio-only IG with adaptive quadrature (completeness checked) and one-second occlusion.
- **Which text it copies:** token-by-token occlusion of the context (the prompt is kept).
- **Controls:** random and energy maps; cascading randomisation of the decoder; deletion/insertion.
- **Action:** a "low audio share" detector (per word and edge rule) compared with log-prob, Whisper's official rule
  and Silero VAD.

## Notes

- `src/__init__.py` disables cuDNN: the development machine had cuDNN 9.19 (cu13) on torch 2.6+cu124. This does not
  affect the results (Whisper only uses two `Conv1d` layers).
- I wrote the code with Claude Code, a generative AI assistant; the design, the analysis and the decisions are mine.

## Sources

FLEURS (Conneau et al., 2022; CC-BY 4.0) · ESC-50 (Piczak, 2015; CC-BY-NC) · Whisper (Radford et al., 2023) ·
Integrated Gradients (Sundararajan et al., 2017) · Sanity checks (Adebayo et al., 2018) · Silero VAD.
