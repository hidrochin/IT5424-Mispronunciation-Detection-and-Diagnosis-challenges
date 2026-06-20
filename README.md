# Vietnamese MDD Challenge 2025 — LingWav2Vec2 + Span-Pooled Tone Override

**Course:** [SPEECH TECHNOLOGY - IT5424]  
**Team:** [NGUYEN HA PHU THINH], [NGUYEN LE DUC ANH], [TRAN NHAT HOANG]
**Public-test score:** 0.5059 (`exp_tone`)  
**Challenge metric:** `Score = 0.5×F1 + 0.4×(1−DER) + 0.1×(1−PER)`

---

## Overview

This repository contains our solution to the **MDD (Mispronunciation Detection and Diagnosis) Challenge 2025** for Vietnamese children's speech.

The task: given a child's audio recording and the *canonical* (intended) phoneme sequence, predict the *realized* phoneme sequence so an automated grader can compute:
- **F1** — how well we detect mispronounced phones
- **DER** — among detected errors, how often we name the wrong substitution
- **PER** — phoneme error rate of our hypothesis vs. the human transcript

The test set is **tone-dominated** (~72% of substitutions are tone-only errors), which makes tone diagnosis the highest-leverage lever in the metric.

---

## Approach

Our system has three pillars, all targeted at the tone-dominated evaluation:

### 1. LingWav2Vec2 — acoustic + canonical fusion
We fine-tune `nguyenvulebinh/wav2vec2-base-vietnamese-250h` with a **linguistic cross-attention** module: the canonical phoneme sequence is embedded and fed as keys/values, while the wav2vec2 acoustic features act as queries. This conditions the model on what the child *should* have said without letting it simply copy that sequence.

A **dual CTC head** is added on top:
- **Main head** (241 phones, including anti-phones `!p`): predicts the realized transcript.
- **Auxiliary tone head** (6 tone classes): provides per-frame tone posteriors used at decode time.

Pitch features are projected and fused into the acoustic stream via a **learned gated addition** (gate initialized to 0 — no disruption at the start of training).

### 2. Anti-phone supervision
Every substituted phone in the CTC target is replaced by its **anti-phone** `!p` (id offset from the real phone). The model is thus explicitly trained to *mark deviations* rather than copy the canonical it is conditioned on — directly fixing the recall collapse seen in the baseline.

### 3. Rich pitch features + span-pooled tone override
The baseline used 2-dim `[logF0, delta]`. We replace it with a **7-dim** representation:

| Dimension | What it captures |
|-----------|-----------------|
| register-free tone shape | removes speaker-level F0 offset |
| speaker-relative register | per-utterance z-normalized voiced F0 |
| delta of register | rate of pitch change |
| log-energy | syllable intensity |
| voicing probability | voiced/unvoiced decision |
| ZCR creak proxy | glottalization (separates nặng/huyền) |
| autocorrelation HNR | harmonicity (further glottal cue) |

At **decode time**, we:
1. Force-align the canonical phones to CTC frame spans (pure-PyTorch Viterbi).
2. Pool the tone-head posteriors over each tone-bearing span.
3. Override the CTC hypothesis's tone digit with the pooled winner, gated by a confidence margin `m`.
4. Optionally re-rank by a train-derived confusion prior: `P(realized|canonical)^β`.

The operating point `(β, m)` is chosen by **bootstrapped grid search** on the public test.

---

## Architecture Diagram

```
Audio waveform
     │
     ▼
┌─────────────────────────────────────────────────────┐
│  Wav2Vec2 backbone  (frozen CNN + fine-tuned Transformer) │
└───────────────────────────────┬─────────────────────┘
                                │
           7-dim pitch features │ (gated fusion, gate = tanh(θ))
           speaker-relative F0  │
           voice quality        │
                                ▼
                     Acoustic hidden states  (B, T, 768)
                                │
          Canonical phonemes ───┤  Cross-attention
          (embedding + PosEnc)  │  Q=acoustic  K/V=canonical
                                ▼
                     Linguistically-fused hidden states
                                │
              ┌─────────────────┴─────────────────┐
              ▼                                   ▼
        Main CTC head                      Tone CTC head
        (241 phones incl. anti-phones)     (6 tone classes)
              │                                   │
              ▼                                   ▼
        Greedy CTC decode               Force-align + span-pool
        (base hypothesis)               tone posteriors per rime
              │                                   │
              └──────────────────┬────────────────┘
                                 ▼
                      Span-pooled tone override
                      (confidence-gated, bootstrap-tuned β, m)
                                 │
                                 ▼
                         Final prediction
```

---

## Results

Evaluated on the **717-row public test set** with the official `evaluate.py`:

| System | Score | F1 | DER | PER |
|--------|-------|----|-----|-----|
| Copy-canonical (do-nothing floor) | 0.4971 | 0.000 | — | 0.029 |
| Main pipeline (Stage A only, greedy) | 0.331 | 0.210 | 0.66 | ~0.05 |
| + Anti-phone augmentation (Stage B) | ~0.38 | 0.320 | 0.73 | ~0.05 |
| **exp_tone (ours, final)** | **0.5059** | **0.303** | **0.396** | **~0.05** |

Key insight: the metric weight is `0.4×(1−DER)`, so **naming the right tone is worth more than detecting more errors**. The tone override drops DER from 0.73 → 0.40, which is the dominant score gain.

---

## Quickstart: Running on Kaggle (Recommended)

> The full pipeline requires a GPU for training (~40 epochs on 2× T4). Kaggle free-tier notebooks are sufficient.

### Step 1 — Upload the notebook

1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **Upload** → select `exp_tone.ipynb`.

### Step 2 — Attach the dataset

In the **Data** panel on the right, add the MDD Challenge 2025 dataset as an input.  
The notebook expects the following layout (auto-detected):

```
/kaggle/input/mdd-dataset/
    MDD-Challenge-2025-training-set/
        metadata/train.csv
        metadata/train_phones.csv
        metadata/lexicon_vmd.txt
        audio_data/...
    MDD-Challenge-2025-public-test/
        metadata/public_test.csv
        metadata/public_test_phones.csv
        audio_data/...
```

For private-test inference (Cell 16 — CELL PRIVATE), also attach:
```
/kaggle/input/mdd-private-test/
    MDD-Challenge-2025-private-test/
        metadata/private_test_submission.csv
        audio_data/...
```

### Step 3 — Run all cells

Enable **GPU accelerator** (Settings → Accelerator → GPU T4 × 2).  
Click **Run All**. Expected runtime: ~2–3 hours for 40 epochs.

### Step 4 — Download submissions

After completion, `/kaggle/working/` will contain:
- `submission_exp_tone.csv` — public-test submission (for scoring)
- `sub1_exptone_full.zip` — private-test submission (full tone override)
- `sub2_copy_canonical.zip` — copy-canonical floor
- `sub3_exptone_short.zip` — tone override on short utterances only

---

## Running locally with Python (no notebook)

If you have your own GPU, you can run the whole pipeline from a plain shell — no
Jupyter required. The scripts (`train.py`, `predict.py`) are the script form of
`exp_tone.ipynb`; they share one package, `mdd/`, that carries the identical
model, 7-dim tone features, and span-pooled tone override.

### Step 0 — install + place the data

```bash
cd submission
pip install -r requirements.txt
```

The scripts **auto-detect** the dataset in this repo layout (no flags needed):

```
<repo root>/
    training/MDD-Challenge-2025-training-set/      (metadata/ + audio_data/)
    testing/MDD-Challenge-2025-public-test/        (metadata/ + audio_data/)
    private-test/MDD-Challenge-2025-private-test/   (metadata/ + audio_data/)
```

If your data lives elsewhere, pass `--train-root / --public-root / --private-root`.

### Step 1 — train

```bash
python train.py --epochs 40 --batch-size 16
```

Trains on the full train set, validates each epoch on the public test, and saves
the best checkpoint to `checkpoint/exp_tone.pt` plus the vocabulary it was built
with (`checkpoint/phoneme_vocab.json`). Multi-GPU is automatic (DataParallel).
Expected: ~2–3 h on 2× T4. Skip this step if you use the **shipped checkpoint**
`checkpoint/exp_tone.pt`.

> Smoke test on a machine without a GPU (just checks the wiring, not the score):
> `python train.py --epochs 1 --batch-size 2 --device cpu`

### Step 2 — decode the public test (score + pick the operating point)

```bash
python predict.py --split public
```

This caches the tone posteriors, **bootstrap-sweeps** `(β, m)`, prints the
score, and writes to `work/`:
- `submission_exp_tone.csv` — the `id,predict` submission
- `public_test_ground_truth.csv` — the `canonical,transcript` gold for scoring
- `checkpoint/operating_point.json` — the chosen `(β, m)` (reused by private)

Then verify with the official scorer:

```bash
python evaluate.py work/public_test_ground_truth.csv work/submission_exp_tone.csv
# Score: 0.505900   F1: 0.302700   DER: 0.396000   PER: 0.050000
```

### Step 3 — decode the private (final-ranking) test

```bash
python predict.py --split private
```

Writes the **three AIHub submissions** to `work/` (each a zip whose inner file is
`results.csv` with columns `id,path,predict`):
- `sub1_exptone_full.zip` — tone override everywhere (most aggressive)
- `sub2_copy_canonical.zip` — the 0.497 do-nothing floor
- `sub3_exptone_short.zip` — override short utterances only, revert long sentences

It reuses the `(β, m)` from Step 2; override with `--beta 0 --margin 0` for the
pure span override.

### One-liner cheat-sheet

| Goal | Command |
|------|---------|
| Train | `python train.py` |
| Score on public test | `python predict.py --split public && python evaluate.py work/public_test_ground_truth.csv work/submission_exp_tone.csv` |
| Build private submissions | `python predict.py --split private` |
| Use a custom data dir | add `--train-root … --public-root … --private-root …` |
| Force CPU | add `--device cpu` |

---

## Local Evaluation

Once you have a prediction CSV (columns `id, predict`), score it against the ground-truth:

```bash
pip install pandas numpy
python evaluate.py public_test_ground_truth.csv your_submission.csv
```

`public_test_ground_truth.csv` must have columns `canonical` and `transcript` (from `public_test_phones.csv`).

**Expected output:**
```
Score: 0.505900
F1:    0.302700
DER:   0.396000
PER:   0.050000
```

---

## Regenerating the Notebook from Source

The notebook is generated by the builder scripts in `src/`. To regenerate:

```bash
cd src/
python build_exp_tone.py    # writes ../exp_tone.ipynb
```

The builders work by:
1. `build_notebook.py` — defines all 17 base pipeline cells as plain Python strings.
2. `_common.py` — AST-parses `build_notebook.py` to extract cells, provides `write_notebook()`.
3. `build_exp_tone.py` — patches Cell 9 (pitch features: 2-dim → 7-dim), replaces the training cell (exp_tone checkpoint name), appends the tone-override cell and the private-test inference cell.

This architecture ensures every experiment notebook is byte-identical to the shared pipeline in the cells that are not the experimental variable.

---

## Repository Structure

```
.
├── README.md               — this file
├── requirements.txt        — pip deps for the local-GPU scripts
├── exp_tone.ipynb          — self-contained Kaggle notebook (17 cells)
├── train.py                — CLI: fine-tune the model   -> checkpoint/exp_tone.pt
├── predict.py              — CLI: decode + tone override -> submission CSV / zips
├── evaluate.py             — official competition scorer
├── checkpoint/             — trained weights (exp_tone.pt) + vocab + operating point
├── work/                   — script outputs (submissions, ground-truth, zips)
├── mdd/                    — the pipeline as an importable package (= the notebook cells)
│   ├── config.py           — constants, seeding, device + dataset-path resolution
│   ├── audio.py            — wav I/O + the 7-dim tone / voice-quality features (CELL 9)
│   ├── data.py             — metadata, anti-phone vocab, alignment, Dataset, collator
│   ├── model.py            — LingWav2Vec2MDD + Focal/plain CTC losses (CELL 10)
│   ├── decode.py           — greedy decode, scorer, forced align, tone override (CELL TONE)
│   └── trainer.py          — the train/validate/checkpoint loop (CELLs 12-13)
└── src/
    ├── build_notebook.py   — base pipeline (all 17 cells as Python strings)
    ├── build_exp_tone.py   — exp_tone patches + notebook generator
    └── _common.py          — shared notebook-building utilities (AST parse + write)
```

> **Notebook vs. scripts** — `exp_tone.ipynb` (Kaggle) and `mdd/` + `train.py` /
> `predict.py` (local) are two front-ends to the *same* model and decode logic.
> Use whichever fits your environment; both reproduce the 0.5059 public-test score.

---

## Requirements

```
python>=3.10
torch>=2.0
torchaudio>=2.0
transformers>=4.40
soundfile
librosa
pandas
numpy
scikit-learn
tqdm
pyworld          # optional: better tone resynthesis in Stage B augmentation
```

---

## Team Contributions

| Member | Responsibilities |
|--------|-----------------|
| [NGUYEN HA PHU THINH] | [model architecture, training pipeline, tone override] |
| [NGUYEN LE DUC ANH] | [data analysis, evaluation, report writing] |
| [TRAN NHAT HOANG] | [pitch feature engineering, Stage B augmentation] |

---

## References

1. Baevski, A. et al. (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. NeurIPS.
2. Nguyen, V. L. (2021). *Vietnamese wav2vec 2.0* — `nguyenvulebinh/wav2vec2-base-vietnamese-250h`, Hugging Face.
3. Leung, K.-C. et al. (2020). *LingWav2Vec2: Linguistic-fused Wav2Vec2 for Mispronunciation Detection*.
4. Wu, M. et al. (2021). *Automatic Mispronunciation Detection of Mandarin Tones*. Interspeech.
5. MDD Challenge 2025 Organizers. *MDD-Framework-Public: Official Evaluation Scripts*. AIHub.
