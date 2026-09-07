# TB Screening Triage

A CNN that flags chest X-rays with TB-suggestive findings for **priority
radiologist review**. Built for the high-burden, low-resource screening
context WHO already endorses AI-assisted triage for — the goal isn't to
diagnose, it's to re-order the queue so the radiologist looks at the
highest-risk films first when review capacity is the bottleneck (as it
routinely is in South African community screening programs).

**This is a triage aid, not a diagnostic device.** Every case — flagged or
not — still needs clinical review. The model's job is to reduce time-to-review
for likely-positive films, not to replace a radiologist's read.

## How it works

1. A DenseNet121 backbone (ImageNet-pretrained) is fine-tuned for binary
   TB-vs-normal classification.
2. Because the classifier is a screening tool, the operating threshold is
   **not** the default 0.5 cutoff. It's tuned on a held-out validation set to
   hit a target sensitivity (default 95%) — missing a TB case is far more
   costly than a false alarm that just gets bumped up the review queue.
3. Every flagged image gets a **Grad-CAM overlay** showing which regions of
   the film drove the score, so the reviewing radiologist sees *why* it was
   flagged (e.g. upper-lobe opacity, cavitation) rather than a bare number.

## Dataset

[`tawsifurrahman/tuberculosis-tb-chest-xray-dataset`](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset)
on Kaggle (downloads anonymously via `kagglehub`, no API key needed) —
4,200 512x512 PNG chest X-rays (3,500 Normal / 700 TB), assembled by Rahman
et al. (Qatar University / Dhaka University / Malaysia) from the NLM
Shenzhen set, the Belarus set, the NIAID (India) set, and the RSNA China
set. The NLM's own direct-download mirrors (Shenzhen/Montgomery) were
unreachable (403) when this was built, so this pre-combined, pre-curated
release was used instead.

### Known limitation: source-artifact shortcut learning (verified, partially mitigated, confirmed via cross-source holdout)

This dataset's Normal images are 88% from RSNA (3,094/3,500) while its TB
images are entirely from Belarus + NLM (306+394) — **the label is almost
perfectly confounded with data source**. A first training run hit a
suspicious 0.9999 test AUC, so this was investigated directly rather than
reported at face value:

- **Color-tint shortcut (severe, now fixed):** Normal images were saved as
  pure grayscale (R=G=B exactly, 0/400 sampled had any tint). TB images
  averaged a +15.9 blue-channel bias and 3.6x more near-pure-white pixels
  (redaction boxes over patient info). A logistic regression using *only*
  channel-color statistics — no anatomy at all — scored **0.78 AUC**.
  `src/dataset.py`'s `_preprocess()` now forces every image through
  grayscale conversion before the model ever sees it, which removes this
  cue entirely.
- **Residual border/framing shortcut (partially mitigated, not eliminated):**
  even after grayscale + a 6% border crop + CLAHE contrast normalization, a
  probe using only whole-image mean/std/corner-brightness — again, zero
  anatomy — still scored **0.815 AUC**. Different sources crop/pad/collimate
  differently, and that structural signature survives simple preprocessing.
- **Lung-field segmentation (implemented):** the actual fix — cropping to
  the lung field before classification, which is exactly what the dataset's
  original paper (Rahman et al.) does and why its title includes
  "Segmentation" — is now implemented. A small U-Net (`src/segmentation_model.py`,
  trained by `src/train_segmentation.py` on paired Shenzhen + Montgomery
  chest-X-ray/lung-mask data) predicts a per-pixel lung mask; `src/lung_crop.py`
  thresholds that mask, takes its bounding box (+5% padding), and crops the
  X-ray to it *before* the classifier's own border-crop + CLAHE step ever
  sees the image — see "Lung-field segmentation" below for how it wires in
  and what it changed.

**Bottom line:** treat this build's same-source sensitivity/specificity
numbers as a pipeline proof-of-concept, not a validated detector — and
don't trust them at all for a new deployment site. Lung segmentation
measurably reduces the source-artifact shortcut but does not eliminate it,
and a direct cross-source check (see "Cross-source generalization" below)
confirms the practical consequence: evaluated on a chest-X-ray source it
never trained on, AUC drops from ~1.00 to ~0.72-0.77 and sensitivity at the
validation-tuned threshold collapses to 1.7-3.4%. Real deployment would
need, at minimum, per-site threshold recalibration on local data plus
validation against a local South African clinic population before any
triage claims — the same-source numbers above are not a substitute for
either.

### Lung-field segmentation

`src/lung_crop.py` applies a U-Net trained on Shenzhen + Montgomery
chest-X-ray/lung-mask pairs (downloaded via `scripts/download_segmentation_data.py`,
manifest built by `scripts/prep_segmentation_data.py`, trained by
`python -m src.train_segmentation`) to crop every image to its predicted
lung bounding box before the TB classifier's own preprocessing runs. This
model reached **0.956 validation Dice**. If no lung pixels clear the mask
threshold (e.g. a badly out-of-distribution input), the crop is skipped and
the original image passes through unchanged, rather than cropping to an
empty region.

It's wired in end-to-end: `src/train.py` and `src/infer.py` both load the
trained segmentation checkpoint automatically when present (`--no-lung-crop`
disables it in `src/train.py`; `src/infer.py` and the Streamlit app degrade
gracefully with a warning if no segmentation checkpoint exists yet). The
segmentation model itself is a separate artifact — `models/segmentation_model.pt`
+ `models/segmentation_config.json` — trained independently of the TB
classifier.

**Retrained classifier, lung-crop enabled (10 epochs, same split):** test AUC
0.9997, sensitivity 0.962 / specificity 0.998 at the tuned threshold (0.789)
— essentially indistinguishable from the pre-lung-crop baseline (AUC 1.0000,
sensitivity 0.981, specificity 1.000, threshold 0.943; kept as
`models/best_model_pre_lungcrop.pt` / `config_pre_lungcrop.json` for
comparison). **That similarity doesn't mean lung-crop failed** — it means
this metric can't see the thing it's supposed to fix. The test split comes
from the same source-mixed pool as training, so a model can ace it by
exploiting the same source shortcut through lung-cropped images just as
easily as through raw ones (this is exactly the "same-source-mixed splits
can't reveal source-generalization" gap called out above).

To actually measure whether lung-crop reduces the shortcut, the zero-anatomy
structural probe from the color-tint/border investigation above (image
mean/std + four corner-brightness features, no CNN, no lung anatomy) was
rerun on the same 600-image stratified sample through both preprocessing
pipelines, so the two numbers are directly comparable:

| Preprocessing | Structural-shortcut probe AUC |
|---|---|
| border-crop + CLAHE only (previous pipeline) | 0.890 |
| lung-crop → border-crop + CLAHE (new pipeline) | 0.832 |

Lung-cropping measurably reduces the shortcut (**-0.06 AUC**) but doesn't
eliminate it — 0.832 is still far above the 0.5 that shortcut-free
preprocessing would score using zero anatomical information. Different
source hospitals evidently still differ in overall exposure/contrast and
lung-field framing even after cropping to the segmented lung region.
Eliminating it fully would likely need cross-source intensity
normalization (e.g. histogram-matching lung crops across sources) or,
more robustly, training on a dataset where the TB/Normal label isn't
confounded with source in the first place — lung segmentation alone,
implemented here, is a real but partial mitigation, not a fix.

### Cross-source generalization (the actual test)

Everything above was still an indirect proxy — an anatomy-blind probe, not
the classifier itself, and not evaluated on a source the classifier never
trained on. `scripts/prep_montgomery_eval.py` + `src/eval_cross_source.py`
close that gap directly: the **NLM Montgomery County set** (138 images, 80
Normal / 58 TB, with its own clinical-reading labels) is a fifth source that
is **not** part of any of the four sources in the classifier's training data
(Belarus, RSNA, NIAID India, NLM Shenzhen) — it just happens to already be
sitting on disk because `src/train_segmentation.py` uses it for lung masks.
Evaluating the trained classifier on it, unseen, is the direct test of
whether it learned TB pathology or the source shortcut:

| Model | Same-source test AUC | **Montgomery (cross-source) AUC** | Sensitivity @ tuned threshold |
|---|---|---|---|
| Pre-lung-crop baseline | 1.000 | **0.769** | **0.017** (1.7%) |
| Lung-crop (current) | 0.9997 | **0.715** | **0.034** (3.4%) |

**This is the real result, and it's not good.** AUC collapses from ~1.00
same-source to ~0.72-0.77 cross-source for both models — well above chance
(0.5), so the models did learn *some* transferable signal, but nowhere near
what the same-source numbers suggested. Worse, at the threshold each model
was tuned to hit ~95% sensitivity on its own validation data, sensitivity on
Montgomery **falls to 1.7-3.4%** — the model would miss nearly every real TB
case at a new site while still reporting a confident-looking 95%-sensitivity
number from its own paperwork. That's not a rounding error; that's the
exact failure mode a triage tool cannot have. Lung-crop did not fix this —
if anything cross-source AUC is slightly *lower* than the pre-lung-crop
baseline here (though with only 58 positive cases, that specific ordering
isn't a claim either model is meaningfully "better"; the shared collapse is
the finding).

Two separate problems are visible in these numbers, and they need different
fixes: (1) **ranking degrades** (AUC 1.00 → ~0.7), meaning the features
driving predictions don't fully transfer to a new source; (2) **the decision
threshold catastrophically fails to transfer** even where ranking is still
okay, because it was tuned on one source's probability distribution and
never recalibrated for another. Re-run this check yourself with
`python -m src.eval_cross_source --manifest data/processed/montgomery_eval_manifest.csv`.

#### Threshold recalibration: fixes problem (2), exposes the real size of problem (1)

`--recalibrate` splits the held-out set into a calibration half and a test
half, re-tunes the threshold for 95% target sensitivity on the calibration
half only (the way a new deployment site would, using its own small labeled
sample instead of trusting a threshold computed elsewhere), and reports
sensitivity/specificity on the other half under both thresholds:

| Model | Original threshold: sens / spec | **Recalibrated threshold: sens / spec** |
|---|---|---|
| Pre-lung-crop baseline | 0.0% / 100% | **93.1% / 20.0%** |
| Lung-crop (current) | 3.4% / 100% | **100% / 10.0%** |

Recalibration does exactly what it should: sensitivity jumps from
near-zero to 93-100%, confirming that a real chunk of the original collapse
really was a threshold-transfer bug, fixable in seconds with no retraining
using nothing but a small labeled local sample — this is a strong argument
for **always recalibrating the threshold per deployment site**, never
trusting a threshold computed on a different population, even before any
further model work.

But look at the specificity it costs: **10-20%.** That's the honest price
of only ~0.72-0.77 cross-source AUC — hitting 95% sensitivity on a
mediocre ROC curve forces the threshold so low that most Normal images get
swept up too. For a *triage* tool, flagging 80-90% of everything isn't
prioritization, it's just noise; the queue stops being useful even though
technically almost no TB case is missed. **Recalibration is necessary but
not sufficient** — it converts a silently-dangerous failure mode (looks
confident, catches ~0%) into an honestly-weak one (catches ~everything,
including nearly everything else too), which is the safer direction to
fail in given a missed TB case is costlier than a false alarm, but it
doesn't make the tool usable at a new site on its own. Closing problem (1)
— the actual ranking gap — needs the harder fixes below. Reproduce the
recalibration check with
`python -m src.eval_cross_source --manifest data/processed/montgomery_eval_manifest.csv --recalibrate`.

### Attempts at closing the ranking gap: more data + stronger augmentation

Two free levers were tried, both keeping the Montgomery holdout untouched
(no risk of leaking it into training) and both keeping val/test unchanged
(so every metric reported above stays comparable):

- **More source-diverse training data.** `scripts/add_shenzhen_training_data.py`
  adds the raw NLM Shenzhen set (662 images, already downloaded locally for
  segmentation-mask training) into the classifier's manifest as new
  **train-split-only** rows. Since Shenzhen is one of the combined Kaggle
  dataset's own 4 source sets, most of it turned out to already be present:
  a perceptual-hash dedup check (validated in tests against the exact
  resize the Kaggle release applies) found **565 of 662 Shenzhen images
  were near-duplicates already in the manifest** and excluded them — only
  **97 genuinely new images** (52 Normal / 45 TB) got added
  (`data/processed/manifest.csv`: 4,200 → 4,297; original preserved as
  `manifest_pre_shenzhen.csv`). A free, larger, TB-labeled dataset
  (TBX11K) would have added far more volume, but every public copy found
  requires Kaggle authentication, which this project's anonymous-download
  approach doesn't use — noted here as the natural next data source if that
  changes.
- **Stronger cross-domain augmentation.** `src/dataset.py`'s training
  transform (train split only — inference/eval pipelines are untouched)
  gained: wider brightness/contrast jitter (0.15 → 0.25), a random gamma
  curve shift (0.7-1.4x, simulating nonlinear exposure differences that
  brightness/contrast jitter alone doesn't cover), random Gaussian blur
  (simulating sharpness differences across scanners), random erasing after
  normalization, and slightly wider rotation (7° → 10°).

Both changes are bundled into one retrain rather than measured in isolation
(each full retrain costs ~3+ hours on this CPU-only setup, so an ablation
of every combination wasn't practical) — see the results table below for
what the combination actually achieved on the Montgomery cross-source
check.

**Retrained classifier, augmentation + expanded manifest (10 epochs):**
same-source test AUC 0.9991 (sensitivity 0.933 / specificity 1.000 at the
newly tuned threshold 0.712) — in line with every prior version. The number
that matters is Montgomery again:

| Model | Same-source AUC | **Cross-source (Montgomery) AUC** | Sens @ tuned threshold | Sens / spec @ recalibrated threshold |
|---|---|---|---|---|
| Pre-lung-crop baseline | 1.000 | 0.769 | 1.7% | 93.1% / 20.0% |
| Lung-crop only | 0.9997 | 0.715 | 3.4% | 100% / 10.0% |
| **Lung-crop + augmentation + Shenzhen data** | 0.9991 | **0.834** | **13.8%** | **96.6% / 25.0%** |

**This is real, measurable progress — the first intervention in this whole
investigation that actually moved cross-source AUC in the right direction**
(0.715 → 0.834, +0.12), past even the original pre-lung-crop baseline. Two
free, modest changes (97 extra images, standard augmentation) recovered
more cross-source generalization than lung segmentation did on its own.
Recalibrated specificity at 95%-target sensitivity also improved (10% →
25%) — still far from clinically usable (a triage queue that flags 75% of
Normal cases isn't doing its job), but the direction and magnitude confirm
the diagnosis was right: source-diversity and domain-robustness, not
segmentation alone, are the actual lever for this problem. The natural
next increment is more of the same medicine at larger scale — a
larger free source-diverse dataset (TBX11K, if Kaggle auth becomes
available) would likely move this further than anything already tried.

## Setup

```bash
pip install -r requirements.txt
python scripts/download_data.py   # caches the dataset via kagglehub, writes data/raw/dataset_path.json
python scripts/prep_data.py       # builds a stratified train/val/test manifest at data/processed/manifest.csv

# Lung-field segmentation model (optional but on by default in src.train / src.infer):
python scripts/download_segmentation_data.py   # caches Shenzhen + Montgomery mask data
python scripts/prep_segmentation_data.py        # builds data/processed/segmentation_manifest.csv
python -m src.train_segmentation --epochs 10    # trains the U-Net, saves models/segmentation_model.pt

python -m src.train --epochs 10   # fine-tunes DenseNet121 (lung-cropped input), saves models/best_model.pt + models/config.json
# python -m src.train --epochs 10 --no-lung-crop   # to train on raw border-crop + CLAHE input instead

# Cross-source generalization check (uses the segmentation download above; no separate download):
python scripts/prep_montgomery_eval.py           # builds data/processed/montgomery_eval_manifest.csv
python -m src.eval_cross_source --manifest data/processed/montgomery_eval_manifest.csv
python -m src.eval_cross_source --manifest data/processed/montgomery_eval_manifest.csv --recalibrate

# Optional: fold in more source-diverse training data (dedup-checked against manifest.csv):
python scripts/add_shenzhen_training_data.py
```

## Usage

**Single-image triage (CLI):**
```bash
python -m src.infer --image path/to/xray.png
```
Prints the TB probability, the triage flag, and saves a Grad-CAM overlay
next to the input image.

**Interactive demo (Streamlit):**
```bash
streamlit run app/streamlit_app.py
```
Upload an X-ray, see the flag decision and Grad-CAM heatmap side by side.

**Web app (TypeScript frontend + FastAPI backend):**

A second, equivalent interactive demo, split into a FastAPI backend that
wraps `src/infer.py` behind an HTTP API and a React/TypeScript frontend
(Vite) that renders the same priority-queue UI as the Streamlit app. The
model runs in Python either way — the frontend never touches PyTorch, it
only calls `/api/model-info` and `/api/triage`.

```bash
# terminal 1 - backend (needs models/best_model.pt + models/config.json, see Setup above)
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000

# terminal 2 - frontend
cd frontend
npm install
npm run dev   # http://localhost:5173, proxies /api to localhost:8000
```

## Project layout

```
scripts/download_data.py              # kagglehub dataset download
scripts/prep_data.py                  # builds data/processed/manifest.csv (stratified split)
scripts/download_segmentation_data.py # Shenzhen + Montgomery lung-mask data download
scripts/prep_segmentation_data.py     # builds data/processed/segmentation_manifest.csv
scripts/prep_montgomery_eval.py       # builds data/processed/montgomery_eval_manifest.csv (cross-source holdout)
scripts/add_shenzhen_training_data.py # dedup-merges raw Shenzhen images into manifest.csv (train split only)
src/dataset.py             # PyTorch Dataset + transforms (border-crop, CLAHE, optional lung-crop)
src/lung_crop.py            # loads the segmentation U-Net, crops images to their lung bounding box
src/segmentation_model.py    # U-Net for lung-field segmentation
src/segmentation_dataset.py   # PyTorch Dataset for paired image/lung-mask training data
src/train_segmentation.py      # trains the segmentation U-Net, saves models/segmentation_model.pt
src/model.py                     # DenseNet121 / ResNet18 backbone builder
src/train.py                      # training loop, class-weighted loss, threshold tuning, test-set report
src/eval_cross_source.py           # evaluates a trained classifier on an out-of-source holdout manifest
src/gradcam.py                     # Grad-CAM overlay generation
src/infer.py                        # single-image inference CLI
app/streamlit_app.py                 # interactive triage demo
models/                               # best_model.pt + config.json, segmentation_model.pt + segmentation_config.json
outputs/                               # training history, saved Grad-CAM overlays
tests/                                  # pytest suite (see Testing below)
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The suite (`tests/`) covers preprocessing (grayscale/crop/CLAHE/lung-crop),
the `Dataset` class, model construction for both backbones, Grad-CAM
target-layer resolution and overlay generation, the sensitivity-targeted
threshold tuner, end-to-end single-image inference against a tiny untrained
checkpoint, the manifest train/val/test splitter, a mocked `download_data.py`,
the full train -> tune-threshold -> save-checkpoint pipeline run end-to-end
on synthetic data (with and without lung-crop enabled), the segmentation
U-Net's architecture and its own train -> save-checkpoint pipeline, the
lung-bounding-box prediction and crop logic (including its no-lung-detected
fallback), the Montgomery cross-source manifest builder, the cross-source
evaluation report (including its single-class-manifest guard), and
Streamlit app startup/error states. It runs entirely on CPU
against synthetic images and untrained backbones — no dataset download, no
ImageNet weights fetch, no GPU required. Tests that exercise lung-crop use a
tiny untrained U-Net fixture, never the real trained segmentation checkpoint,
so they stay isolated from that binary artifact. Full suite runs in well
under 30 seconds.

This is unit/integration coverage for the *code*, not clinical validation of
the *model* — see the dataset limitations section above for what that would
still require.
