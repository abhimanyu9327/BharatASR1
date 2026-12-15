# BharatASR

Fine-tuning Wav2Vec2 for Indian-accented English speech recognition.

`facebook/wav2vec2-base-960h` is trained on LibriSpeech (mostly American English) and makes many
mistakes on Indian-accented speech. I fine-tuned it on about 14 hours of Indian-accented English
and evaluated it on **481 speakers it never heard during training**.

| Test set (1,731 clips, 481 unseen speakers) | WER | CER |
|---|---|---|
| Pretrained `wav2vec2-base-960h` | 25.48% | 11.24% |
| **Fine-tuned (this project)** | **13.22%** | **5.22%** |

Fine-tuning cuts word errors by **48% (relative)**.

## Results

### Training

![Training curves](docs/figures/training.png)

- Trained for 5 epochs; the best validation WER was **9.83% at epoch 5**.
- Train loss is higher than validation loss because dropout and SpecAugment are on while
  training and off during evaluation.
- Validation WER was still falling at epoch 5, so a longer run would probably help a little.

### Test set, clean and with white noise

| Condition | Clips | Pretrained WER | Fine-tuned WER | Relative reduction |
|---|---|---|---|---|
| Full test set, clean | 1,731 | 25.48% | 13.22% | 48% |
| Noise subset, clean | 200 | 26.26% | 13.67% | 48% |
| Noise subset, +10 dB SNR | 200 | 66.19% | 36.25% | 45% |
| Noise subset, 0 dB SNR | 200 | 97.61% | 81.75% | 16% |

![WER with white noise](docs/figures/noise.png)

- **The accent gain mostly carries over to moderate noise:** at +10 dB, fine-tuning still cuts
  errors by 45%.
- **Both models break down in heavy noise:** at 0 dB the gain shrinks to 16%. The model was
  fine-tuned on clean audio only, so this is expected. Training with noise augmentation is the
  natural next step.
- Validation WER (9.83%, 8 speakers) is lower than test WER (13.22%, 481 speakers). The test set
  has far more speakers, so it is the more reliable estimate.

## Data

- **Dataset:** [`pengyizhou/accented_english`](https://huggingface.co/datasets/pengyizhou/accented_english),
  pinned to revision `4a80d83`. It contains English sentences read aloud (clip IDs follow
  AESRC2020) with an accent label. I use only the rows labelled `INDIAN`.
- **Finding the right files:** the full dataset is about 18 GB. `scripts/find_shards.py` uses
  DuckDB to read only the `accent` column from the Hub and finds the 8 parquet shards that contain
  Indian rows, so nothing else is downloaded.
- **Audio:** 15,083 clips (20.4 hours), all mono 16 kHz WAV. Every clip's format is checked
  while it is written to disk.

### Speaker-disjoint splits

The official `valid` split shares all 38 of its speakers with `train`, so validating on it would
measure how well the model remembers voices, not how it handles new speakers. Instead:

- **Validation:** whole speakers held out from the official `train` split, about 20% of the clips,
  chosen with a fixed seed (42).
- **Test:** the official `test` split, unchanged. None of its speakers appear in train or
  validation.
- **The official `valid` split is not used.**

| Split | Clips | Speakers | Hours |
|---|---|---|---|
| Train | 10,137 | 30 | 13.83 |
| Validation | 2,683 | 8 | 3.65 |
| Test | 1,731 | 481 | 2.15 |

`check_speaker_disjoint` raises an error if any two splits share a speaker.

## Model and training

- **Model:** `facebook/wav2vec2-base-960h` (95M parameters), pinned to revision `22aad52`, with
  its CTC head and character vocabulary reused as is. Transcripts are uppercased to match that
  vocabulary; the Indian transcripts contain only letters, spaces and apostrophes, so nothing is
  lost.
- **Loss:** CTC, averaged per clip (`ctc_loss_reduction="mean"`).
- **What is trained:**
  - The CNN feature encoder is frozen.
  - The transformer and CTC head are fine-tuned (90M trainable parameters).
- **Input:** each waveform is normalised to zero mean and unit variance, as the model expects.
  Batches are zero-padded, with an attention mask.
- **Optimiser:** AdamW, learning rate 3e-5, weight decay 0.01, gradients clipped at norm 1.0.
  No learning-rate schedule.
- **Batching:** batch size 4 with 4 gradient-accumulation steps, so 16 clips per update.
- **Model selection:**
  - After every epoch, the model is evaluated on validation.
  - The checkpoint with the lowest validation WER is kept.
  - Training stops early if validation WER fails to improve for 2 epochs.
- **SpecAugment:** the checkpoint's defaults (time masking only).
- **Hardware:** a Kaggle T4 GPU, about 15 minutes per epoch, fp32.
- **Smoke test:** before the real run, the full training script runs on 8 clips used as both train
  and val. Loss and WER must fall, which catches pipeline bugs in about a minute.

## Evaluation method

- **Decoding:** greedy CTC (take the most likely token per frame, merge repeats, drop blanks).
  No language model.
- **Metrics:**
  - WER and CER are corpus-level: total edits divided by total reference words or characters,
    not an average of per-clip rates.
  - References and hypotheses are normalised the same way before scoring.
  - CER ignores spaces.
- **Batch size 1:** every clip is evaluated alone, so there is no padding (see engineering notes).
- **The test set is used only once,** after training, for the final comparison. Nothing was tuned
  on it.
- **Noise:**
  - White Gaussian noise is added to the raw waveform before normalisation, at a target SNR.
  - The noise power is the clip's mean power divided by `10^(SNR/10)`.
  - The noise is seeded per clip from the seed and the clip ID, so both models hear exactly the
    same noisy audio.
  - Noise is tested on a fixed random subset of 200 test clips (167 speakers, 14.7 minutes).
  - The measured SNR on those clips is within 0.08 dB of the target.

## Engineering notes

### Pretrained baseline WER depended on the eval batch size

The same pretrained model on the same test clips gave different WER depending only on batch size:

| Eval batch size | Pretrained WER | Fine-tuned WER |
|---|---|---|
| 1 | 25.48% | 13.22% |
| 4 | 28.61% | 13.21% |
| 8 | 30.96% | 13.25% |

- **Cause:** wav2vec2-base uses `feat_extract_norm="group"`. Its first conv layer has a GroupNorm
  that normalises each channel over the whole time axis, **including the zero padding**.
- The attention mask only reaches the transformer, not this CNN. So the more padding a clip gets,
  the more its features change.
- The fine-tuned model was trained on padded batches and is barely affected; the pretrained model
  never saw padding during its training.
- **Fix:** evaluate with batch size 1, so the baseline is not inflated and the comparison is fair.
- The epoch-0 validation WER in `reports/train_history.jsonl` (22.30%) was measured on padded
  batches of 4, which is why it is left out of the training figure.

### NaN loss on the first training step

- **Symptom:** the first Kaggle run evaluated fine, then the first training step gave a NaN loss.
- **Cause:** `wav2vec2.masked_spec_embed` (the vector SpecAugment writes into masked frames) is not
  in the checkpoint. transformers 5.20.2 (Kaggle's version) leaves it uninitialised, holding
  whatever was in memory, sometimes NaN. It is only used in training mode, which is why
  evaluation worked.
- **Fix:** `load_model` initialises it explicitly (uniform in [0, 1)), which works with any
  transformers version.
- The finiteness check in `train_one_epoch` stopped the run at step 1 instead of after hours of
  training on garbage.

## Limitations

- **One dataset of read speech.** Spontaneous speech, phone audio and code-switching
  (Hindi-English) are not tested.
- **Few training speakers:** 30. More speaker variety would likely help more than more epochs.
- **White noise only.** Real noise (babble, traffic) behaves differently.
- **The SNR is measured over the whole clip, including pauses,** so during speech the true SNR
  is somewhat worse than the label.
- **One training run with one seed,** so the numbers come without error bars.
- **Greedy decoding without a language model.** An n-gram LM would likely lower WER further.
- **Dataset licence:** the dataset card does not list one, so this project uses the data for
  learning and research only and does not redistribute it.

## How to reproduce

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Data (downloads about 3.8 GB of parquet shards and writes about 2.2 GB of WAV files, then the splits):

```
python scripts/inspect_dataset.py
python scripts/prepare_audio.py
python scripts/build_splits.py
pytest -q
```

`scripts/find_shards.py` found the shard list in `configs/data.yaml`; it only needs to be run
again for a different accent.

Training needs a GPU; I used a Kaggle T4. Smoke test first, then the real run:

```
python scripts/make_smoke_splits.py
python scripts/train.py --data-config configs/smoke_data.yaml
rm -rf checkpoints reports
python scripts/train.py
```

Evaluation (about 7.5 minutes on an Apple-silicon Mac) and figures:

```
python scripts/evaluate.py
python scripts/make_figures.py
```

## Project layout

```
configs/
  data.yaml             dataset id, revision, shard list, paths, split settings
  train.yaml            model id and revision, training hyperparameters
  smoke_data.yaml       paths for the 8-clip smoke test
scripts/
  find_shards.py        find which shards contain Indian-accent rows
  inspect_dataset.py    counts, speakers, speaker overlap, character set
  prepare_audio.py      write WAV files and the manifest
  build_splits.py       speaker-disjoint train/val/test splits
  make_smoke_splits.py  8 clips as both train and val
  train.py              fine-tune, keep the best checkpoint by val WER
  evaluate.py           pretrained vs fine-tuned on test, clean and with noise
  make_figures.py       README figures
src/bharatasr/
  text.py               transcript normalisation and the CTC vocabulary
  decode.py             greedy CTC decoding
  metrics.py            edit distance, corpus WER and CER
  noise.py              seeded white noise at a target SNR
  training.py           model loading, training epoch, evaluation
  data/
    config.py           YAML loading
    hub.py              shard download from the Hugging Face Hub
    audio.py            WAV format check and loading
    splits.py           speaker-disjoint split and overlap check
    dataset.py          PyTorch dataset: waveform and token ids
    collator.py         padding and attention mask for batches
tests/                  37 unit tests (pytest)
docs/figures/           training.png, noise.png
```
