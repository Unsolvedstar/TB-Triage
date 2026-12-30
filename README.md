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

1. A segmentation U-Net crops each film to its lung fields. RAD-DINO, a network
   that Microsoft trained on 880,000 chest X-rays, reads the crop. A small
   classifier, trained here, gives each of 100 parts of the lungs a TB score,
   and the film's score comes from all of them. This is the current model, v3.
   Earlier versions used a DenseNet-121. See "v3" below.
2. Because the classifier is a screening tool, the operating threshold is
   **not** the default 0.5 cutoff. It is set to find a target share of TB
   (default 95%) at hospitals that the scoring model had not seen. Missing a
   TB case is far more costly than a false alarm that just gets bumped up the
   review queue.
3. Every flagged image gets a **heatmap** of the parts' scores, so the reviewing
   radiologist sees *why* it was flagged (e.g. upper-lobe opacity, cavitation)
   rather than a bare number. Measured against radiologists' lesion boxes, its
   hottest point lands on a lesion in 91% of TB films (a random point:
   20%). Treat it as a pointer to look at, not an outline of the disease (see
   "Research" below).
4. A film that is not flagged can still get a **"Lung changes"** label. It comes
   from a second check for any lung disease, such as pneumonia, and never
   changes the TB score or flag (see "Second check" below).

## v3: better at hospitals it has not seen (December 2026)

**Summary.** v3 is in the app since 24 December 2026. Its aim was fewer mistakes at
hospitals the model has not seen, where v2.1 did badly. To measure that, each of
five hospital sets was left out of training in turn. v3's recipe tells TB films from
the others there with a mean AUC of 0.963, against 0.821 for v2.1's. Where 90% of
the TB films are found, it wrongly flags 7% of the other films, against 54%.

| Hospital left out of training | Films (TB) | v2.1's recipe: AUC, specificity at 90% sensitivity | v3's recipe: the same | v3's recipe at its own cut-off: sensitivity / specificity |
|---|---|---|---|---|
| TBX11K, China | 8,346 (796) | 0.763, 28% | **0.933, 81%** | 95% / 65% |
| Shenzhen, China | 662 (336) | 0.814, 43% | **0.970, 97%** | 92% / 96% |
| Kaggle "NLM" portion | 793 (390) | 0.966, 92% | **0.981, 99%** | 96% / 84% |
| Montgomery, USA | 138 (58) | 0.869, 45% | **0.970, 100%** | 91% / 99% |
| New Delhi, India | 278 (125) | 0.692, 22% | **0.960, 90%** | 100% / 41% |
| **Mean** | | 0.821, 46% | **0.963, 93%** | 95% / 77% |

"Research", experiment 11, gives the method, the rule that was fixed beforehand and
the caveats.

**What is new**

- **Another network.** RAD-DINO is a vision transformer (ViT-B/14) that Microsoft
  trained, without labels, on 882,775 chest X-rays. It reads the lung crop at 280 px
  with the film's own contrast. It is not trained further here (`src/rad_dino.py`).
- **It reads the lungs part by part.** One linear layer gives each of 10 x 10 parts
  a TB score. The film's score lies above their mean and below the highest, so
  disease in one corner is not averaged away. The layer learned from film labels
  only (`scripts/rad_dino_probe.py`).
- **Every hospital counts the same** in training, so the largest set does not decide.
- **2,995 more films without TB** in training: pneumonia and other abnormalities
  from the RSNA challenge set, next to the 10,201 films of v2
  (`data/processed/manifest_v3.csv`).
- **The cut-off comes from hospitals that the scoring model had not seen**: each
  training hospital with both classes was left out in turn. v2.1 took it from the
  training hospitals' own films, and it found too little TB elsewhere.

**The model in the app, on the same films as v2.1.** v3 never trained on any of them.
It was scored on the internal test films once, when it was finished. Still, most of
them are not untouched: Montgomery, New Delhi and the test films of TBX11K and the
Kaggle "NLM" portion had helped to choose the recipe (experiment 11). AUC with its 95%
interval, the rest at each model's own cut-off (`outputs/eval/rad_dino.json`):

| Films | AUC: v2.1 | AUC: v3 | TB found: v2.1, v3 | Others flagged: v2.1, v3 | Others flagged where 90% of TB is found: v2.1, v3 |
|---|---|---|---|---|---|
| Internal test (1,484; 199 TB) | 0.966 (0.945-0.981) | 0.965 (0.952-0.975) | 95%, 94% | 13%, 21% | 7%, 10% |
| – within TBX11K (872; 99 TB) | 0.974 (0.950-0.989) | 0.957 (0.933-0.976) | 97%, 95% | 12%, 25% | 6%, 13% |
| – within Kaggle "NLM" (115; 48 TB) | 0.961 (0.907-0.993) | 0.998 (0.994-1.000) | 92%, 100% | 9%, 13% | 6%, 0% |
| Montgomery, USA (138; 58 TB) | 0.849 (0.779-0.917) | **0.967 (0.929-0.994)** | 74%, 91% | 18%, 4% | 56%, 2.5% |
| New Delhi, India (278; 125 TB) | 0.692 (0.632-0.755) | **0.950 (0.925-0.972)** | 78%, 100% | 50%, 50% | 76%, 13% |
| Pakistan (3,008; 2,494 TB)† | 0.752 (0.729-0.773) | **0.934 (0.925-0.942)** | 94%, 96% | 79%, 67% | 68%, 17% |

†Its TB films and its other films come from different image sources, so these numbers
partly measure that (experiment 2).

At its training hospitals v3 is as good as v2.1 overall, and somewhat weaker within
TBX11K. At the outside hospitals it is far better.

**What it costs**

- **More films of other lung disease are flagged at the default cut-off:** 70% of
  pneumonia films, 68% of COVID-19 films and 42% of TBX11K's films with another
  disease, against 41%, 39% and 16% with v2.1. Silicosis stays at four in five. Where
  both models find the same share of TB at the outside hospitals, v3 flags fewer of
  all of these (experiments 8 and 9). A flag means "read this film first", not "this
  is TB".
- **A longer queue at the training hospitals:** it flags 31% of the internal test
  films, v2.1 24%.
- **Photographed films, and small films that are also compressed, need a cut-off of
  their own.** At the default one v3 flags 92% and 85% of those without TB (v2.1: 74%
  and 65%), although it ranks them better than v2.1 does (experiment 3).
- **The model file is larger:** 173 MB instead of 28 MB. The app is not slower: with
  either model, scoring takes about 0.7 seconds per film on an 8-core laptop. With
  receiving included, 138 full-size films (20 megapixels each) took 145 seconds.
- **RAD-DINO is shared for research only.** Its licence (MIT) allows any use, but its
  makers say it is not meant for clinical practice. Settle that with them before
  clinical or commercial use.

**Why the default cut-off aims at 95% of TB.** At the five hospitals left out it finds
91% to 100% and flags 23% of the other films on average. Aimed at 90%, it would flag
only 11%, but find 82% to 97% (`unseen_hospital.py --sensitivity 0.9`). A missed case
costs more than a false alarm. In the app, a site chooses its own target when it
calibrates.

**Going back to v2.1.** Copy `models/best_model_v2.1.pt`, `config_v2.1.json`,
`ood_stats_v2.1.npz` and `lung_changes_v2.1.json` over `best_model.pt`,
`config.json`, `ood_stats.npz` and `lung_changes.json`, then restart the backend.

## v2 and v2.1: more data and a chest-X-ray backbone (December 2026)

v3 replaced v2.1 in the app on 24 December 2026. This section describes the two
versions before it. Its data section also holds for v3.

**Summary.** v2 is trained on 3x more films from more hospitals, including
3,750 "sick but not TB" films (other lung disease), and on a backbone that
has already seen ~800k chest X-rays. On held-out films from the hospitals
where TB and non-TB films share a scanner, it ranks TB far better than v1
(AUC 0.976 vs 0.780 inside TBX11K). On the one clean external site
(Montgomery) its AUC ties v1's, and its default threshold transfers much better
there, though v1 does better at the high-sensitivity end. On the Pakistan set
it is much worse than v1. That set turned out to be confounded by image source,
which v1 appears to exploit (see below).

**v2.1** is v2 with its classifier refitted on 2,000
extra copies of training films shrunk to 256 px. Research showed that v2 had
partly learned "blurry = TB". v2.1 matches v2 on full-size films and holds up
far better on small or photographed ones. See "Research", experiment 5.
On a third external site added later (DA/DB, New Delhi: experiment 6), both
v2 and v2.1 do much worse than v1, apparently because they read very sharp,
heavily processed films as TB.

### Data (`scripts/build_training_manifest.py` → `data/processed/manifest_v2.csv`)

| Source | Train | Val | Test | Notes |
|---|---|---|---|---|
| Kaggle TB database: RSNA (normal) | 2,172 | 453 | 445 | single-class source |
| Kaggle TB database: Belarus (TB) | 207 | 44 | 52 | single-class source |
| Kaggle TB database: "NLM" portion | 561 | 117 | 115 | both classes |
| NLM Shenzhen, raw (all 662) | 662 | – | – | train only |
| TBX11K: healthy / sick-but-not-TB / TB | 6,599 | 875 | 872 | both classes; official val split halved into val + test |
| **Total** | **10,201** | **1,489** | **1,484** | |

- **TBX11K** (Liu et al., "Rethinking Computer-aided Tuberculosis Diagnosis",
  CVPR 2020; `scripts/download_tbx11k_data.py`) adds hard negatives: 3,800 films with
  other lung disease, labelled not-TB. None of these were in v1's data.
- **Less source-label confounding.** In v1's data about 80% of films came from
  a source that holds only one class (all Belarus films are TB, all RSNA films
  normal), so "which hospital" alone predicted the label. In v2 it is 26%.
- **Leakage check** (`scripts/check_split_overlap.py`). The public sets
  re-package each other, and TBX11K and the Kaggle set each contain internal
  duplicates. Matching every val/test film against every training film on
  its lung crop found **87 val/test films that were copies (55 pixel-identical)
  or repeat films of the same patient**. They are dropped
  (`outputs/split_overlap.csv`). The external sets have no matches (best
  match 0.915 Montgomery, 0.881 Pakistan, against ~0.92 for same-patient repeats).
- **The Kaggle "NLM" portion is not Shenzhen + Montgomery**, although its
  per-class counts equal theirs exactly (406 = 326 + 80, 394 = 336 + 58).
  Neither full-frame nor lung-crop matching finds any of its films in the raw
  Shenzhen or Montgomery sets, and the closest pairs are visibly different
  people. Montgomery therefore remains an unseen external site.

### Model

1. **Backbone:** DenseNet-121 from [TorchXRayVision](https://github.com/mlmed/torchxrayvision)
   (`densenet121-res224-all`), pretrained on ~800k chest X-rays from NIH,
   CheXpert, MIMIC-CXR, PadChest and others. It is wrapped so it takes the same
   preprocessed input as v1 (`src/model.py`, `densenet121_cxr`).
   **Licence caveat:** some of those training sets (CheXpert, MIMIC-CXR) are
   licensed for research only. Check that before any clinical or commercial use.
2. **Classifier:** logistic regression on the frozen 1,024-d features
   (`scripts/linear_probe.py`), regularisation chosen on validation AUC, then
   folded into the network's last layer so the app runs one ordinary
   checkpoint. Each feature's standard deviation is floored at the median.
   Without that floor, near-constant features got weights up to 1.5 million
   and the score swung on tiny input changes.
3. **Also tried:** fine-tuning the last dense block from the probe (AdamW,
   cosine schedule, BatchNorm statistics fixed). It fits the training films
   better but validates worse (best val AUC 0.960 vs 0.971), so it was not
   used.
4. **Selection rule.** v2 was picked by highest validation AUC, a rule fixed
   before comparing on external sites. From v2.1 on:
   - candidates within 0.005 validation AUC of the best count as tied, since
     differences that small are far inside the bootstrap interval;
   - a tie goes to the candidate with the higher AUC on the 256-px stress
     films (`scripts/research/shortcut_stress.py`, or `source_mix_probe.py`
     for probes). Every validation film is full resolution, so validation AUC
     cannot see blur sensitivity.

   This rule was set *after* the research below, which included the external
   sites, so v2.1's external numbers are not a clean test. External sites are
   only reported. (They were looked at during development, so they are no
   longer untouched.)

### Results (same films for every model; AUC with 95% bootstrap CI)

| Model | Internal test, pooled (1,484) | Within TBX11K (872, 99 TB) | Within Kaggle "NLM" (115, 48 TB) | Montgomery (138, 58 TB) | Montgomery spec. at 90% sens.* | Pakistan (3,008)† |
|---|---|---|---|---|---|---|
| v1: ImageNet DenseNet-121, Kaggle data | 0.921 (0.898-0.942) | 0.780 (0.724-0.830) | 0.999 (0.997-1.000) | 0.834 (0.759-0.896) | 56% | 0.935 (0.926-0.943) |
| v2: CXR DenseNet-121 + probe (deployed until v2.1) | **0.968 (0.949-0.983)** | **0.976 (0.953-0.990)** | 0.971 (0.926-0.997) | 0.839 (0.766-0.906) | 33% | 0.698 (0.675-0.720) |
| **v2.1: v2 probe refitted with 256-px copies (deployed until v3)** | 0.966 (0.945-0.981) | 0.974 (0.950-0.989) | 0.961 (0.907-0.993) | 0.849 (0.779-0.917) | 44% | 0.752 (0.729-0.773) |
| v2 fine-tuned last block (not selected) | 0.950 (0.927-0.969) | 0.967 (0.944-0.983) | 0.936 (0.875-0.981) | 0.874 (0.812-0.932) | 48% | 0.695 (0.673-0.717) |
| v1 + v2 probe ensemble (not selected) | 0.966 (0.949-0.978) | 0.918 (0.880-0.950) | 0.999 (0.997-1.000) | 0.867 (0.800-0.926) | – | 0.891 (0.876-0.904) |

Validation AUC (the selection criterion): v1 0.921, v2 probe **0.971**,
v2.1 0.970, fine-tuned 0.960, ensemble 0.967. \*Threshold chosen on Montgomery itself,
so a best case; with 58 TB films this point rests on the hardest ~6 of them.
†Source-confounded; see below.

At each model's own validation threshold (95% target sensitivity):

| | v1 | v2 | v2.1 |
|---|---|---|---|
| Internal test sensitivity / specificity | 64% / 99% | 93% / 88% | 95% / 87% |
| Internal test films flagged | 10% | 23% | 24% |
| TBX11K TB films flagged | 35% | 93% | 97% |
| TBX11K "sick but not TB" films flagged | 4% | 16% | 16% |
| Montgomery sensitivity / specificity (no site calibration) | 14% / 100% | 69% / 85% | 74% / 83% |
| Internal specificity at 90% sensitivity* | 71% | 95% | 93% |

Readings:

- **TB detection where scanner and population are shared** (within TBX11K):
  0.780 → 0.976, and the intervals do not overlap. At its validation
  threshold v1 flagged only 35% of TBX11K TB films; v2 flags 93%.
- **Montgomery** (one US hospital, both classes from one scanner, 58 TB):
  AUC 0.834 → 0.839, a tie within wide intervals. v2's default threshold
  transfers far better (69% sensitivity / 85% specificity before any site
  calibration, against v1's 14% / 100%). But at the high-sensitivity end,
  where triage operates, v1's curve is better here: 56% vs 33% specificity at
  90% sensitivity. The fine-tuned variant scored best on Montgomery (0.874),
  but worse on validation, so the rule did not pick it. With 58 TB films none
  of these Montgomery differences is conclusive. Calibrate on local films
  either way.
- **Pakistan** drops from 0.935 to 0.698. This set's TB films are mostly
  photographed or digitised films with handwritten annotations; its normal
  films are uniform clean digital images. A probe trained on TBX11K alone
  scores this set at 0.381, *below chance*. A disease detector cannot be
  anti-correlated with TB; a detector of image source can. A probe trained on
  the Kaggle data alone (where TB = old digitised Belarus films, normal =
  clean RSNA digital films) scores 0.888. So v1's 0.935 most likely rewards
  the "old film = TB" shortcut its data teaches. If your films are digitised
  or photographed analogue films, validate on your own data first.
- The **v1 + v2 ensemble** (mean of logits) is a reasonable alternative if
  your site resembles the Pakistan set: it keeps most of v2's gain on hard
  negatives and most of v1's Pakistan score. It validates slightly lower
  (0.967 vs 0.971) and needs two networks per film, so it is not the default.

Reproduce with `scripts/evaluate_model.py` (per-model reports and per-film
probabilities) and `scripts/compare_models.py` (this table). The v1 model is
kept as `models/best_model_augmented_shenzhen.pt`.

## Research: what the model looks at and where it breaks (December 2026)

Experiments 1 to 10 were made with v2 and v2.1, and "deployed" there means one of
those two. Where v3 was measured as well, its result is added. Experiment 11 led
to v3, and experiment 12 uses v3. Everything runs through the same pipeline as the app. Scripts are in
`scripts/research/`, results (CSV and figures) in `outputs/research/`, unit tests
in `tests/test_research.py`. Lists of single films and figures that show films are
not on GitHub; the scripts make them again.

**What changed in the app because of them**

- The model is now v3, chosen by how well its recipe does at hospitals it has not
  seen (experiment 11). Before it, experiment 5 had led to v2.1.
- The heatmap now shows the TB score of each part of the lungs. The DenseNets' came
  from Grad-CAM, first on a layer that saw 32 of the network's 1,024 channels, then on
  all of them (experiment 1).
- The low-resolution warning now fires below 512 px instead of 200 px (experiment 3).
- Films that are not flagged as TB can get a "Lung changes" label from a second
  check (experiment 9). It never changes a TB score or flag.
- The app no longer changes its threshold by itself. It suggests one, by a rule that
  finds the TB it aims for, and a person accepts it (experiment 12).

**Main findings**

- **Another network finds TB far better at new hospitals (experiment 11).** Over five
  hospitals, each left out of training in turn, v3's recipe reaches a mean AUC of
  0.963 and v2.1's 0.821.
- **Most weaknesses found in v2.1 are gone in v3:** sharpened films (experiment 7),
  the New Delhi machines (6) and the gap between women and men (10).
- **Two are not.** Other lung disease is still often flagged as TB (8, 9), and so are
  photographed films and small compressed ones (3).
- **Heatmaps:** v2's heatmap was no better than chance until the layer
  change. v3's hottest point lies on a lesion in 91% of TB films.
- **Resolution:** v2 learned part of "blurry = TB" from the Kaggle sources.
  Training on low-resolution copies largely removes this.
- **Dataset labels:** in most public datasets the label can be read from the
  film's corners.
- **Shortcut check:** v2's TBX11K accuracy survives matching on those corners.
- **Local adaptation:** with v2, a local correction beats a threshold-only re-tune
  once a site has about 20 confirmed films per class. With v3 a threshold-only re-tune
  already leaves 18% false alarms at Montgomery and 19% in New Delhi, against 62%
  and 81% with v2.1. At Montgomery v3's default cut-off does better still, with 4%
  (experiment 4).
- **A threshold from a site's own films has to allow for the films it has not seen.**
  The app's first rule aimed at 95% of TB and found 92%, or 80% where only flagged
  patients were ever tested for TB. The rule it uses now finds 95%, and 92% in that worst
  case (experiment 12).
- **A third external site (DA/DB, New Delhi) reversed the v1/v2 ranking.** v1
  scores 0.875 and v2.1 0.692; v3 scores 0.950. The v2.x scores track sharpness
  there, but softening the films does not lower them (experiment 7).
- **Sharpening:** v2.1 ranks sharpened films no better than chance. Training
  on sharpened copies fixes that (experiment 7), but not DA/DB.
- **Silicosis is mistaken for TB:** v2.1 flags 65 of 80 open silicosis films
  that have no known TB, v3 66 (experiment 8).
- **So are COVID-19 and pneumonia:** v3 flags 68% and 70% of these patients, against
  15% of normal films. v2.1 flagged fewer (39% and 41%), but only because it missed
  more TB: where both find the same share of TB, v3 flags fewer. A separate "lung
  changes" check marks most of the rest (experiment 9).
- **Women got more false alarms than men with v2.1:** 29% against 25% of people
  without TB. With v3 they do not (experiment 10).

### 1. Do the heatmaps point at the disease? (`heatmap_localization.py`)

**Films.** 197 TB films from TBX11K's validation and test splits have
radiologists' lesion boxes: 155 active TB, 36 latent, 6 both.

**Method.** For each film the app's own analysis runs: lung crop, score, then a
TB-targeted Grad-CAM mapped back onto the full film. A "hit" means the
hottest point lies inside a box. The baseline is the chance that a random
point in the analysed region lands in a box: 20%. Where several points are equally
hot, the share of them inside a box counts. 96% of box area falls inside the lung
crop.

| Heatmap layer | Model | Peak inside a lesion box (95% CI) | Share of heat inside boxes | Random point / uniform heat |
|---|---|---|---|---|
| last dense layer's conv (before) | v1 | 30% (24-37) | 29% | 20% |
| last dense layer's conv (before) | v2 | **16% (11-21)** | 21% | 20% |
| `norm5` (now) | v1 | 30% (24-37) | 25% | 20% |
| `norm5` (now) | **v2** | **51% (44-58)** | 27% (24-30) | 20% |
| `norm5` (now) | v2.1 (deployed) | 52% (45-59) | 27% (25-30) | 20% |
| none: the parts' own scores | **v3** (experiment 11), added later | **91% (87-95)** | 71% (69-74) | 20% |

**What this shows**

- **The old heatmap was no better than chance for v2.** v2's classifier is a
  linear probe over all 1,024 channels, and the old layer covers only the
  last dense layer's 32. v1 was fine-tuned end to end, which apparently
  concentrated more of its signal in that layer.
- **On `norm5`, v2's peak lands on a lesion in about half of TB films.**
  - Active TB: 54%, against a 21% baseline.
  - Latent TB: 36%, against a 15% baseline.
- **The overlay is still a pointer, not an outline.** In the other half of TB
  films the hottest spot is elsewhere, and only about a quarter of the heat
  falls inside the boxes.
- **Flag rates on the same films:** v2 flags 93% of active and 89% of latent
  TB. v1 flags 34% and 28%.
- **v2.1 behaves the same as v2.** Peak on a lesion in 52% of TB films
  (active 55%, latent 33%), and it flags 94% of active and 97% of latent TB.
- **v3 needs no Grad-CAM, and its heatmap points at the disease.** It shows the score
  of each part of the lungs. The hottest point lies on a lesion in 93% of films with
  active and 82% with latent TB, and 95% of the lesions get some colour. The colours
  also follow the film's own score, so a film with a low score stays faint or empty.
  That scale was chosen on the validation films. v3 flags 95% of active and 92% of
  latent TB.

Figures: `heatmap_examples.png` (v1 to v3), `heatmap_examples_norm5.png` (v1 to v2.1)
and `heatmap_examples_last_conv.png` (before).

### 2. How much of each dataset's label is visible outside the lungs? (`label_leakage.py`)

**Method.** A gradient-boosted classifier is cross-validated within each
dataset. It sees only one of three things:

- the film's corners: four 15% squares covering shoulder, air, arm and abdomen
- its outer 12% frame
- its original pixel size

0.5 means no leakage.

| Dataset | Size only | Corners only | Outer frame |
|---|---|---|---|
| Pakistan (external) | 0.52 | **0.99** | 0.99 |
| Montgomery (external, one scanner) | 0.54 | 0.66 | 0.57 |
| TBX11K val+test | 0.50 | **0.88** | 0.95 |
| Kaggle "NLM" val+test | 0.50 | **0.90** | 0.97 |
| Kaggle RSNA normal vs Belarus TB (v1's main sources) | 0.50 | **0.95** | 0.98 |

**Reading the table.**

- Montgomery shows how much the corners reveal for legitimate reasons, such as
  body build and positioning: 0.66.
- Everywhere else the label is far more visible from the corners. So TB and
  non-TB films come from different acquisition chains.
- That includes TBX11K, the dataset used here as the cleanest internal measure.

**Does either model use that signal?** Each model's AUC was recomputed using
only TB/non-TB pairs whose corners look alike: pairs within the same quintile
of the corners-only score.

| | v2: overall → matched corners | v1: overall → matched corners | Pairs compared |
|---|---|---|---|
| TBX11K test | 0.976 → **0.969** (0.948-0.986) | 0.780 → 0.767 | 15% |
| Kaggle "NLM" test | 0.971 → 0.964 | 0.999 → 1.000 | 10% |
| Kaggle RSNA vs Belarus test | 0.961 → 0.970 | 0.999 → 1.000 | 7% |
| Montgomery | 0.839 → 0.842 | 0.834 → 0.818 | 18% |
| Pakistan | 0.698 → 0.631 | 0.935 → 0.939 | 5% |

**Reading the table.**

- **v2 holds up within TBX11K.** Its AUC barely changes when corners are
  matched, so its accuracy there does not rest on the acquisition signal the
  corners carry.
- **This check is necessary but not sufficient.** A source can also be
  recognised from inside the lungs: noise, sharpness, processing.
- **v1 stays perfect on its own training sources** even among matched films.
  That fits it recognising the source from inside the lung crop
  (experiment 3).

### 3. Does the score move when only the acquisition changes? (`shortcut_stress.py`, `resolution_curve.py`)

**Films.** 99 TB and 99 non-TB films from TBX11K's test split. They come from
one source, so the clean baseline has no source difference.

**Method.** Each film was altered and re-scored through the full app pipeline.
Two measures:

- **Shift:** the mean change in the TB logit, as a share of the clean gap
  between TB and non-TB films. 100% would turn a typical normal into a typical
  TB film.
- **Newly flagged:** non-TB films below threshold when clean and above it
  when altered.

| Alteration | v2 non-TB shift | v2 non-TB newly flagged | v2 AUC (clean 0.978) | v1 non-TB shift | v1 non-TB newly flagged |
|---|---|---|---|---|---|
| Shrunk to 256 px | **+57%** | **73%** | 0.755 | +5% | 3% |
| JPEG q60, full size | +11% | 6% | 0.978 | +38% | 6% |
| 256 px + JPEG q60 | +82% | 85% | 0.730 | +71% | 12% |
| Handwriting outside the lungs | 0% | 0% | 0.978 | +3% | 0% |
| Handwriting over a lung | +36% | 52% | 0.930 | +8% | 1% |
| Lead marker | +1% | 1% | 0.978 | +1% | 0% |
| Dark border with a label | +1% | 3% | 0.977 | +1% | 1% |
| Photographed on a lightbox | +119% | 97% | 0.762 | +139% | 47% |

v1 newly flags fewer films only because its threshold is so high: it misses
65% of the TB films here.

**At different resolutions**, scored at each model's threshold:

| Longest side | 512 px (native) | 448 | 384 | 320 | 256 | 192 |
|---|---|---|---|---|---|---|
| v2: non-TB films flagged | 10% | 19% | 24% | 38% | 76% | 77% |
| v2: AUC | 0.978 | 0.962 | 0.940 | 0.883 | 0.755 | 0.686 |
| v2.1 (deployed): non-TB films flagged | 12% | 19% | 21% | 26% | 35% | 48% |
| v2.1 (deployed): AUC | 0.978 | 0.970 | 0.964 | 0.953 | 0.936 | 0.862 |
| v3 (experiment 11), added later: non-TB films flagged | 22% | 24% | 23% | 25% | 25% | 30% |
| v3: AUC | 0.952 | 0.954 | 0.954 | 0.955 | 0.954 | 0.953 |

**What this shows**

- **Markers, borders and writing outside the lungs have no effect.** The
  lung crop removes them.
- **Resolution is v2's weak point.** Below the 512 px of its training films
  it over-calls TB, steeply below 384 px. v2.1 keeps its AUC down to 256 px
  but still flags more normal films as they shrink. v3 is steady down to 256 px.
- **This is part of v2's Pakistan problem.** All 514 Pakistan normals are
  256×256, and v2 flags 87% of them. It is not the whole story: the
  resolution-robust probe in experiment 5 still flags 79% of them.
- **A sharpness check on the training films suggests why**
  (`sharpness_by_class.py`).
  - In the Kaggle sources, TB films are much softer than normals: "softer =
    TB" scores AUC 0.90 within Kaggle "NLM".
  - Kaggle's old digitised Belarus TB films are paired with sharp RSNA normals.
  - So v2 partly learned blur as evidence of TB.
  - In TBX11K and the original Shenzhen set, TB films are if anything sharper.
- **Writing over a lung reads as opacity to v2.** Annotated films need a
  human read.
- **Photographed films break both models.**
- **v1 is the more JPEG-sensitive model.** That fits its "old film = TB"
  shortcut.

**With v3** (`--models v2.1 v3`), the same films, each model at its own cut-off. The
last column uses cut-offs that find 90% of the TB on the films altered that way:

| Alteration | Non-TB films flagged: v2.1, v3 | AUC: v2.1, v3 | Non-TB films flagged where 90% of TB is found: v2.1, v3 |
|---|---|---|---|
| None | 12%, 22% | 0.978, 0.952 | 5%, 14% |
| Shrunk to 256 px | 35%, 25% | 0.936, 0.954 | 24%, 13% |
| JPEG q60, full size | 16%, 32% | 0.977, 0.946 | 4%, 15% |
| 256 px + JPEG q60 | 65%, **85%** | 0.924, 0.936 | 22%, 16% |
| Handwriting outside the lungs | 12%, 22% | 0.978, 0.953 | 3%, 14% |
| Handwriting over a lung | 40%, 24% | 0.922, 0.934 | 30%, 17% |
| Lead marker | 13%, 23% | 0.977, 0.952 | 5%, 14% |
| Dark border with a label | 12%, 23% | 0.972, 0.953 | 6%, 13% |
| Photographed on a lightbox | 74%, **92%** | 0.816, 0.911 | 45%, 34% |

- **Film size alone and writing over a lung hardly change what v3 flags.**
- **Its default cut-off does not hold for small films that are also compressed, or
  for photographed films.** It flags almost all of them. Their scores move less than
  v2.1's do, but v3's cut-off lies close to the scores of films without TB.
- **It still ranks such films better than v2.1.** A site that reads them needs a cut-off
  of its own.
- The app's low-resolution warning stays at 512 px, because small films are often
  compressed too.

Figures: `shortcut_stress.png`, `shortcut_stress_v2.1_v3.png`.

### 4. How many confirmed local films does a new site need? (`site_adaptation.py`)

**Method.** A simulated site confirms k TB and k non-TB films, then takes one
of three approaches:

- **(a) Threshold only:** re-tune the threshold. This is what the app did when
  this was measured. Experiment 12 has the rule it uses now.
- **(b) Local correction:** fit a small correction on top of the deployed
  score. The logit becomes the deployed logit plus a local linear term on the
  backbone features, with shrinkage chosen by inner cross-validation.
- **(c) Local only:** train a probe on the site's own films alone.

Each approach is scored on the site's remaining films, with 100 random draws
per k.

| Montgomery: films per class | 0 | 5 | 10 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| (b) deployed + local correction, AUC | 0.839 | 0.848 | 0.857 | 0.884 | 0.910 | 0.920 |
| (c) local films only, AUC | – | 0.812 | 0.845 | 0.876 | 0.896 | 0.910 |
| (b) gain over deployed, paired | – | +0.009 | +0.017 | +0.047 | +0.069 | +0.080 |
| (b) better than deployed, share of draws | – | 73% | 81% | 96% | 99% | 98% |
| (a) threshold only: sensitivity / specificity | 69% / 85% (default threshold) | 81% / 56% | 92% / 31% | 90% / 39% | 93% / 24% | 93% / 25% |
| (b) local correction: sensitivity / specificity | – | 81% / 59% | 92% / 36% | 92% / 48% | 95% / 44% | 93% / 58% |

**What this shows**

- **A local correction pays off from about 20 confirmed films per class.** It
  lifts Montgomery's AUC by 0.05-0.08 and is better than the deployed model in
  96-99% of draws.
- **It also more than doubles specificity** at the ~93% sensitivity the
  threshold re-tune reaches: 58% vs 25% at 40 per class.
- **Re-tuning the threshold alone reaches the sensitivity target but pays in
  specificity.**
- **Starting from the deployed model matters when local films are few**
  (k = 5: 0.85 vs 0.81). By 20-40 per class, a local-only model catches up.

**Caveats**

- The spread across draws is wide: at k = 40 the middle 90% of draws span
  AUC 0.84-0.97.
- The held-out pool shrinks as k grows, down to 58 films at k = 40.
- **Pakistan reaches AUC 0.96 with 5 films per class, but this is not TB
  detection.** Its classes separate on the corners alone (experiment 2), so a
  local fit learns the site's shortcut within a handful of films. That is the
  risk of local adaptation. Confirm films acquired the same way for both
  classes. The figure (`site_adaptation.png`) carries this caveat.
- **The app does not do (b)**; it only suggests a threshold.
- **v2.1 needs more than a new threshold too.** With its stored scores and the
  app's re-tuning of that time on 20 films per class (200,000 draws), it catches 91% of TB at
  both hospitals, but flags 62% and 81% of the other films.
- **With v3 (experiment 11) a new threshold goes much further.** The same re-tuning
  catches 91% of TB at both hospitals and flags 18% of the other films at Montgomery
  and 19% in New Delhi. How much TB it catches still depends on which 20 films were
  confirmed: the middle 90% of draws span 76% to 100% at Montgomery and 78% to 99% in
  New Delhi.
- **Re-tuning does not pay everywhere.** At Montgomery v3's default cut-off already
  catches the same 91% and flags only 4% of the other films.

### 5. Can the probe unlearn "blurry = TB"? (`source_mix_probe.py`, `linear_probe.py --lowres-copies`)

**Method.** The deployed recipe was refitted on cached features with
different training mixes. The recipe:

- frozen CXR DenseNet features
- a floored scaler
- class-balanced logistic regression, with C chosen by validation AUC
- the threshold set at 95% validation sensitivity

**Mixes compared.**

- **+ 256 px copies:** adds shrunk copies of 1,000 TB and 1,000 non-TB
  training films, with their labels, so blur stops being evidence for either
  class.
- **"Photographed"** is never trained on; it checks that the fix generalises.

**Scoring.** Each mix is scored on the usual sets, and on experiment 3's films
clean, shrunk and photographed. The robustness columns show non-TB films
flagged and AUC.

| Training mix | Val AUC | Internal test | Within TBX11K | Montgomery | Pakistan | Clean | 256 px | Photographed |
|---|---|---|---|---|---|---|---|---|
| All sources (deployed recipe) | 0.972 | 0.967 | 0.975 | 0.831 | 0.689 | 11%, 0.978 | **73%**, 0.753 | **96%**, 0.751 |
| **All sources + 256 px copies** | 0.970 | 0.969 | 0.972 | **0.853** | **0.747** | 12%, 0.975 | **37%**, 0.934 | **71%**, 0.812 |
| Without the Kaggle sources | 0.963 | 0.720 | 0.965 | 0.742 | 0.301 | 11%, 0.966 | 7%, 0.878 | 9%, 0.727 |
| TBX11K only | 0.970 | 0.739 | 0.962 | 0.741 | 0.415 | 10%, 0.963 | 8%, 0.869 | 10%, 0.753 |

(The first row refits the deployed recipe and lands within 0.01 of the
deployed model everywhere.)

**What this shows**

- **Low-resolution copies remove most of the blur cue at no cost on clean
  films.**
  - On 256-px films, AUC goes from 0.75 back to 0.93, and false flags drop
    from 73% to 37%.
  - Photographed films, never trained on, also improve.
  - Montgomery and Pakistan both go up.
- **Dropping the Kaggle sources is not a fix.** It flips the shortcut:
  - those probes score blurry films as *less* TB-like: shrunk TB films flagged
    falls to 51-58%, and photographed TB films to 28-33%;
  - Pakistan falls below chance;
  - Montgomery drops to 0.74.

  The Kaggle films carry real signal as well as the blur cue.

**The candidate, now deployed as v2.1.** `python scripts/linear_probe.py
--lowres-copies 1000 --out models/candidates/cxr_probe_lowres` builds this
probe as a checkpoint. Its standard evaluation (`outputs/eval/cxr_probe_lowres.json`,
`comparison_lowres.csv`):

| | v2 | v2.1: v2 + 256 px copies (deployed) |
|---|---|---|
| Validation AUC | **0.971** | 0.970 |
| Internal test, pooled | 0.968 (0.949-0.983) | 0.966 (0.945-0.981) |
| Within TBX11K | 0.976 (0.953-0.990) | 0.974 (0.950-0.989) |
| Within Kaggle "NLM" | 0.971 (0.926-0.997) | 0.961 (0.907-0.993) |
| Montgomery | 0.839 (0.766-0.906) | 0.849 (0.779-0.917) |
| Montgomery sensitivity / specificity at threshold | 69% / 85% | 74% / 83% |
| Pakistan | 0.698 (0.675-0.720) | 0.752 (0.729-0.773) |
| Stress films shrunk to 256 px: AUC, non-TB flagged | 0.755, 76% | 0.936, 35% |
| Stress films photographed: AUC, non-TB flagged | 0.762, 97% | 0.816, 74% |

**Decision: deployed as v2.1 (December 2026).**

- **For:** robustness to resolution is a property that validation AUC cannot
  see. All validation films are at full resolution. On clean films the two
  models are tied: v2 leads by 0.002 validation AUC, well within noise.
- **Cost:** at its own threshold v2.1 flags slightly more of the internal
  test queue (24% vs 23%) and catches more TB (95% vs 93%).
- **Within Kaggle "NLM": −0.010.** This is the one source where blur genuinely
  separated the classes, so a small drop there is expected.

Deploying it changed the selection rule (see "Model", item 4). That rule
change came after seeing these results, external sites included.
v2 is kept as `models/best_model_v2.pt` + `config_v2.json`, with its OOD
statistics in `models/ood_stats_v2.npz`. To roll back, copy them over
`best_model.pt`, `config.json` and `ood_stats.npz`, then restart the backend.

### 6. A third external site: DA/DB, New Delhi (`download_dadb_data.py`, `prep_dadb_eval.py`)

**Data.** DA and DB (Chauhan et al., PLoS One 2014) are 278 films from two
digital X-ray machines at India's National Institute of Tuberculosis and
Respiratory Diseases: DA has 78 TB and 78 non-TB as JPEG, DB has 47 TB and 75
non-TB as 3008-px DICOM. Both classes share each machine. It is the only openly
downloadable TB set found in December 2026 that is neither a repackaged copy
of the sets above nor behind a data agreement. The licence is not stated; the
authors released it publicly.

- **No copies of training films:** the best lung-crop match is 0.872, below
  the 0.92 cutoff (`check_split_overlap.py`).
- **Little label in the corners:** a corners-only classifier scores 0.62
  (Montgomery: 0.66; `label_leakage.py`). Like Montgomery, it is a clean
  test of TB detection.
- **Image size is balanced across classes** within each machine.
- **The out-of-distribution check flags 1.8% of its films**, so they look
  familiar to the model.

**Results** (AUC with 95% bootstrap CI; `outputs/eval/comparison_dadb.csv`):

| | All 278 | DA (156) | DB (122) | DB normals flagged at threshold | Montgomery, for reference |
|---|---|---|---|---|---|
| v1 | **0.875 (0.831-0.913)** | 0.885 | 0.914 | 12% | 0.834 |
| v2 | 0.679 (0.619-0.742) | 0.740 | 0.771 | 83% | 0.839 |
| v2.1 (deployed) | 0.692 (0.632-0.755) | 0.753 | 0.790 | 79% | 0.849 |
| v1 + v2.1 ensemble (mean logit) | 0.835 (0.782-0.884) | – | – | – | 0.877 |
| **v3 (experiment 11)** | **0.950 (0.925-0.972)** | 0.919 | 0.982 | 36% | 0.967 |

**v3 settles most of this.** It finds all 125 TB films. Its default cut-off still
flags 50% of the others, 64% on DA and 36% on DB, so New Delhi needs its own cut-off.

**A correlation, not the cause.** Among non-TB films, sharpness should not
predict the TB score. For v2 and v2.1 it does, strongly:

| Non-TB films: rank correlation of TB score with sharpness | v1 | v2 | v2.1 |
|---|---|---|---|
| DA | +0.14 | +0.39 | +0.39 |
| DB | +0.46 | +0.72 | +0.69 |

DB's films are much sharper than DA's (median high-frequency energy 2.95 vs
2.07 for normals). Within TBX11K, the largest training source, TB films are
the sharper ones (experiment 3, `sharpness_by_class.py`). That suggested v2
had learned "sharp = TB" from TBX11K, as it learned "blurry = TB" from the
Kaggle sources. **Experiment 7 ruled this out as the reason DB is
over-flagged:** blurring the DB films to DA's sharpness does not lower the
v2.x scores. Some of the most confidently flagged DB normals also show
clothing metal (hooks, buttons) over the lungs, which experiment 3 showed
raises the score.

**Caveats.**

- 278 films from one institute.
- How TB was confirmed is not stated.
- Sharpness differs between TB and non-TB films here too ("sharper = TB" AUC
  0.63 on DA, 0.69 on DB). Some of it may be real disease texture.
- DA/DB has now been looked at. A model chosen because it does well here can
  no longer be tested on it fairly.

**Options.**

- **(a) Sharpness-robust probe:** done in experiment 7. It fixes sharpening
  but not DA/DB.
- **(b) Deploy the v1 + v2.1 ensemble:** the best balance over the clean
  external sites before v3 (DA/DB 0.835, Montgomery 0.877). It costs 0.05 within
  TBX11K (0.923 vs 0.974) and runs two networks per film. Not done.
- **(c) Another network:** done in experiment 11.

### 7. Can the probe unlearn "sharp = TB"? (`linear_probe.py --sharp-copies`, `sharpness_stress.py`, `dadb_machine_check.py`)

**Why.** In TBX11K and Shenzhen the TB films are the sharper ones
(experiment 3), the mirror image of the Kaggle blur confound. Experiment 6
suggested this was why DA/DB's "DB" machine is over-flagged.

**What was built.** Two candidates, each the v2.1 recipe plus sharpened
copies of 1,000 TB and 1,000 non-TB training films. The copies use a random
unsharp mask (`src/film_transforms.py`) and go through the full app pipeline.

- **Unweighted:** the copies count like ordinary films, as v2.1's
  low-resolution copies do.
- **Prevalence-matched** (`--match-prevalence`): the copies are half TB, but
  the training films are 14% TB. After class balancing, an altered copy
  counts as 76% TB by weight, against 34% for an unaltered film. So the
  altered look is itself evidence of TB. Weighting each kind of copy to 14%
  TB removes that. This candidate was added after the first stress results
  showed the shift; the shift was found on validation films, not DA/DB.

**Rule, fixed before any results.** A candidate replaces v2.1 only if all
three hold:

1. its validation AUC is within 0.005 of v2.1's;
2. it has a higher mean AUC over three sharpened versions of TBX11K
   validation films (98 TB, 400 non-TB):
   - sharpened, inside the training range;
   - strongly sharpened, beyond it;
   - a "processed look" (multi-frequency processing, never trained on);
3. its AUC on 256-px versions of those films is no more than 0.005 below
   v2.1's.

DA/DB is reported only.

**Stress results** (TBX11K validation films;
`outputs/research/sharpness_stress_summary.csv`):

| | Val AUC | Clean | Sharpened | Strongly sharpened | Processed look (never trained on) | 256 px | Normals flagged: clean / sharpened / 256 px |
|---|---|---|---|---|---|---|---|
| v1 | – | 0.777 | 0.750 | 0.740 | 0.780 | 0.782 | 3% / 6% / 4% |
| v2 | 0.971 | 0.954 | 0.661 | 0.715 | 0.780 | 0.751 | 14% / 53% / 78% |
| v2.1 (deployed) | 0.970 | 0.951 | 0.460 | 0.386 | 0.634 | 0.915 | 16% / 39% / 47% |
| + sharpened copies | 0.972 | 0.955 | 0.949 | 0.823 | **0.866** | 0.914 | 16% / 44% / 43% |
| + sharpened copies, prevalence-matched | **0.973** | **0.957** | 0.947 | **0.851** | 0.830 | **0.916** | 15% / **19%** / **23%** |
| v3 (experiment 11), added later | 0.963 | 0.956 | 0.956 | 0.952 | 0.954 | 0.956 | 24% / 21% / 25% |

- **v2.1 loses its ranking when films are sharpened.** Its AUC is 0.46 on
  mildly and 0.39 on strongly sharpened films. Sharpening pushes its scores
  *down*: at full strength it flags no film at all, TB included. So v2.1 is
  unstable to sharpening rather than simply reading it as TB.
- **Both candidates pass the rule.** Their mean sharpening AUC is 0.879 and
  0.876, against v2.1's 0.493.
- **Prevalence matching removes most of the score shift.** On average,
  sharpened normals move 2% of the way toward a typical TB score (unweighted
  copies: 26%), and 256-px normals 12% (unweighted: 33%). The processed look
  still shifts scores (73%), since it is a different change from the
  training copies.
- **On the internal-test stress films of experiments 3 and 5** (TBX11K test,
  99 per class), the prevalence-matched candidate:
  - scores 0.943 on 256-px films, against v2.1's 0.936;
  - flags 18% of 256-px normals, against 35%;
  - flags 48% of normals given the photographed look (never trained on),
    against 74%.

  So the earlier tie-break (256-px AUC) also picks it.

**Internal and external results** (`outputs/eval/cxr_probe_sharp*.json`):

| | Internal test | Sens / spec at threshold | Montgomery | Pakistan | DA/DB | DB normals flagged |
|---|---|---|---|---|---|---|
| v2.1 (deployed) | 0.966 | 95% / 87% | 0.849 | 0.752 | 0.692 | 79% |
| + sharpened copies | 0.971 | 95% / 87% | 0.850 | 0.683 | 0.718 | 75% |
| + sharpened copies, prevalence-matched | 0.971 | 94% / 87% | 0.850 | 0.669 | 0.700 | 73% |

**DA/DB is not fixed, and sharpness is not the cause**
(`dadb_machine_check.py`, `outputs/research/dadb_db_check.csv`). If a model
read sharpness as TB, softening the 122 DB films should lower its scores.
The test blurred them to DA's sharpness (normals' median 2.95 → 2.27) and
below (1.72). The scores did not fall:

| DB normals flagged | As received | Blurred to DA's sharpness | Blurred further | Gamma 0.6 | Gamma 1.6 |
|---|---|---|---|---|---|
| v1 | 12% | 5% | 4% | 5% | 11% |
| v2.1 | 79% | 89% | 91% | 63% | 81% |
| prevalence-matched candidate | 73% | 84% | 76% | 59% | 81% |

- For v2.1 and the candidate, blurring makes the false alarms worse.
- A different 8-bit mapping of the raw 12-bit DICOM data (gamma 0.6) helps a
  little, so the DICOM conversion is a partial factor at most.
- Within DB, the v2.x models also rank worse than v1 (AUC 0.79 vs 0.91). The
  problem is the ranking as well as the threshold.
- The sharpness correlation in experiment 6 is real but not causal. The
  cause is still unknown.

**Why Pakistan drops** (0.752 → 0.669). Pakistan's TB films look
photographed and its normals do not (experiment 3). A model that reacts less
to the photographed look therefore scores lower there. The prevalence-matched
candidate does react less (48% vs 74% of photographed normals flagged),
which accounts for at least part of the drop. Pakistan is not a clean test
of TB detection.

**Side finding.** v2.1's low-resolution copies have the same weighting flaw.
A low-resolution look still counts as weak evidence of TB: v2.1 flags 47% of
256-px validation normals. Prevalence matching halves that.

**Decision: not deployed; v3 took its place.** The prevalence-matched candidate
(`models/candidates/cxr_probe_sharp_pm`) passes both the new rule and the
earlier tie-break, with the same internal and Montgomery accuracy as v2.1, but
does not fix DA/DB. v3 needs no altered copies: none of these changes moves its AUC
by more than 0.004, and it ranks DA/DB well (experiment 6).

### 8. Is silicosis mistaken for TB, and can open films fix it? (`silicosis_check.py`, `silicosis_pilot.py`)

**Why.** Silicosis and TB look alike on X-ray, and many South African former
miners have one or both.

**Data.** 191 open films (172 different pictures) from five sources: South
Africa's NIOH, the ILO standard films, the NIOSH B Reader syllabus, Japan's
draft standard films and open-access case reports.
`data/processed/silicosis_films.csv` gives each film's reading, licence and
credit. 80 show silicosis, or the same shadows with no disease named, and no
known TB. Only 8 show silicosis with TB.

**v2.1 flags most of them as TB:**

| Films | Flagged as TB | 95% CI |
|---|---|---|
| Silicosis or the same pattern, no known TB | 65 of 80 (81%) | 71-88% |
| Other dust disease | 20 of 39 (51%) | 36-66% |
| Clear films from the same sources | 5 of 10 (50%) | 24-76% |
| Silicosis with TB (should be flagged) | 7 of 8 (88%) | 53-98% |

A stricter cut-off does not solve it: 45 of the 80 score above 0.70 (the
threshold is 0.149). The "unfamiliar film" warning fires on 4 of the 80.

**v3 has the same problem.** It flags 66 of the 80 (83%, 73-89%), 27 of the 39 with
another dust disease, 4 of the 10 clear ones and all 8 with silicosis and TB. At
cut-offs where both models find 90% of the TB at Montgomery and New Delhi, it flags
69% of the silicosis films and v2.1 91%. That is better, but in miners a flag still
does not tell TB from silicosis.

**Trial detector.** Logistic regression on frozen features, silicosis against
everything else. Each silicosis source is scored by a model that never saw it.
False alarms are counted on Montgomery and New Delhi films, which it never saw
either, at the cut-off that catches 90% of silicosis.

| Frozen model | AUC against same-source films without dust disease | TB films called silicosis | Non-TB films called silicosis |
|---|---|---|---|
| DenseNet-121, 224 px (the app's) | 0.87 (0.78-0.95) | 53% (41-69%) | 30% (19-48%) |
| ResNet-50, 512 px | **0.92 (0.85-0.97)** | **36% (22-50%)** | **18% (10-34%)** |

More films help. With the 512-px model, TB films called silicosis fell from
63% with 5 silicosis films in training to 52%, 44%, 41% and 36% with 10, 20,
30 and all of them (38 to 69, depending on the source left out).

**Caveats.**

- These are teaching and case-report films, chosen because the findings are
  clear or unusual. Screening films will be harder.
- The AUC rests on 20 comparison films.
- With only 8 films of silicosis with TB, a model trained on this set could
  learn to dismiss TB in miners. A training set must include people with both.

**Decision: not in the app.** The open films are enough for a trial, not for a
detector that calls a third of TB films silicosis. The published tool that
works on South African miners was trained on about 1,000 silicosis films
(Barker et al. 2025, PMC11982418). Three larger sets exist, but none of them
can be downloaded freely.

### 9. Are COVID-19 and pneumonia mistaken for TB, and can training fix it? (`covid_pneumonia_check.py`, `other_lung_disease_trial.py`, `lung_changes_check.py`)

**Why.** Both can look like TB on X-ray, and v2.1 learned "not TB" mostly from
healthy films.

**Data.** One film each from 735 patients, all at least 512 px on the short
side, because v2.1 over-calls TB on smaller films. None repeats a TB-set film
(one person is in both, on different films).

- COVID-19: 130 patients from journal articles (covid-chestxray-dataset) and
  104 from Arkansas, USA (COVID-19-AR).
- Pneumonia ("lung opacity", 235 patients) and other abnormalities (266), aged
  15 or over, from the RSNA challenge set. They come from the same US hospital
  as the RSNA normals in the TB set.

**v2.1 flags many of them as TB:**

| Films | Flagged as TB | 95% CI |
|---|---|---|
| COVID-19 | 91 of 234 (39%) | 33-45% |
| Pneumonia, RSNA | 97 of 235 (41%) | 35-48% |
| Other abnormalities, RSNA | 74 of 266 (28%) | 23-33% |
| Normal, RSNA (internal test split) | 76 of 445 (17%) | 14-21% |

- **About a third of pneumonia is the better estimate.** In the larger RSNA group
  of experiment 10, v2.1 flags 456 of 1,384 people with pneumonia (33%, 31-35%).
- Here pneumonia was flagged more often on standing (PA) films, the usual view in
  TB screening, than on bedside (AP) films: 31 of 56 (55%) against 66 of 179 (37%).
  The larger group does not confirm that: it is 33% for both.
- A stricter cut-off does not solve it. To flag only 20% of the pneumonia
  films, it would have to rise from 0.149 to 0.60. TB caught at Montgomery and
  New Delhi would then fall from 77% to 54%.
- RSNA's labels describe the film, not a lab test, so some of these patients
  may have had TB.

**Trial 1: a third answer (not in the app).** v2.1's recipe was refitted to
answer healthy, other lung disease or TB, with 4,345 more RSNA films: about a third
each pneumonia, other abnormalities and normal lungs, half PA and half AP,
nobody from the test films.

| | v2.1 | Three answers + RSNA films |
|---|---|---|
| Pneumonia flagged as TB (RSNA) | 97 of 235 (41%) | **38 (16%)** |
| COVID-19 flagged as TB | 91 of 234 (39%) | 62 (26%) |
| Pneumonia, COVID-19 called "other lung disease" | – | 79%, 51% |
| TB caught, Montgomery | 43 of 58 (74%) | **34 (59%)** |
| TB caught, New Delhi | 97 of 125 (78%) | 92 (74%) |
| TB caught, internal test and Pakistan | 95%, 94% | 94%, 94% |

- **Most of the gain does not carry over to other hospitals.** No TB films come
  from RSNA's hospital, so its look became evidence against TB. The fair
  comparison uses cut-offs at which both models catch the same 77% of the TB at
  Montgomery and New Delhi. RSNA's pneumonia then still improves (41% to 26%).
  COVID-19 does not (39%, then 38%), and more films without TB are flagged: 7% to
  18% of TBX11K's healthy films and 50% to 65% in New Delhi.
- Fewer RSNA films (300 to 2,100) gave smaller gains and losses. A model with
  two answers and the same films had the same problem.
- **Silicosis cannot be taught this way with the open films.** With 129 films of
  silicosis and other dust disease added as "other lung disease", each source
  scored by a model that never saw it, silicosis flagged as TB fell from 84% to
  58% at the heaviest weight. TB caught fell too: from 59% to 46% at
  Montgomery, and from 7 to 4 of the 8 people with both diseases.

**Trial 2: a second check beside the TB model (in the app).** v2.1 stays as it
is. A second classifier on the same features learns "any lung disease, TB
included" against "healthy", from the TB set, the same RSNA films and
sharpened copies of 2,000 TB-set films. It labels only films that v2.1 does not
flag, so no film loses its TB flag. Its cut-off labels 10% of the healthy
validation films.

| Films v2.1 does not flag | Labelled "lung changes" | 95% CI |
|---|---|---|
| Pneumonia, RSNA | 124 of 138 (90%) | 84-94% |
| COVID-19 | 86 of 143 (60%) | 52-68% |
| TB missed at Montgomery | 4 of 15 (27%) | 11-52% |
| TB missed at Pakistan | 123 of 148 (83%) | 76-88% |
| TB missed in New Delhi | 28 of 28 (100%) | 88-100% |
| Not TB, New Delhi | 67 of 77 (87%) | 78-93% |
| Not TB, Montgomery | 0 of 66 (0%) | 0-6% |
| Healthy, TBX11K | 5 of 371 (1%) | 1-3% |
| Normal, RSNA | 24 of 179 (13%) | 9-19% |

- Together with v2.1's flags it notices 94% of the pneumonia patients and 76% of
  the COVID-19 patients. Without the RSNA films it labels only 39% of the
  unflagged pneumonia films.
- **It finds sick lungs, not TB.** It cannot tell TB from other diseases (AUC
  0.45 for internal TB films against TBX11K's sick films), so it cannot replace
  v2.1 and it does not reduce v2.1's false alarms.
- **The sharpened copies matter.** Many digital machines sharpen their films.
  Without the copies, the check called 87% of healthy TBX11K validation films
  "lung changes" once they were sharpened. With them it is 9%, and the results
  above barely changed. Much stronger processing still fools it (58% and 93% of
  healthy films in the two hardest tests). Shrinking to 256 px does not (3%).
- In New Delhi it ranks TB above non-TB films much better than v2.1 does: AUC
  0.859 (0.81-0.90) against 0.692. At Montgomery the two are close (0.878 and
  0.849). New Delhi was looked at in experiments 6 and 7, so this needs
  confirming at a site not used before.
- Its default cut-off does not suit New Delhi, where it labels almost every
  film. A new site would need its own.
- The app shrinks films to 2,048 px before it scores them. These measurements
  used full-size films. On 190 films larger than that, shrinking changed 5 TB
  flags and 3 labels, in both directions.

**Decision: in the app**, as a "Lung changes" label on films that are not flagged
as TB. It does not move a film in the queue.

**With v3.** v3 flags more of these patients as TB at its own cut-off, because it is
set to miss far less TB. At cut-offs where both models find the same share of the TB
at Montgomery and New Delhi, it flags fewer:

| Flagged as TB | v2.1, own cut-off | v3, own cut-off | v2.1, 90% of TB found | v3, 90% of TB found |
|---|---|---|---|---|
| Pneumonia, RSNA (235) | 41% | 70% | 67% | **47%** |
| COVID-19 (234) | 39% | 68% | 72% | **47%** |
| Other abnormalities, RSNA (266) | 28% | 53% | 60% | **33%** |
| Normal, RSNA, internal test (445) | 17% | 15% | 44% | **6%** |
| TB, Montgomery and New Delhi (183) | 77% | 97% | 90% | 90% |

The second check was trained again on v3's features and training films. It needs no
sharpened copies any more:

| Films | Flagged by v3 | Labelled "lung changes" among the rest | Neither |
|---|---|---|---|
| Pneumonia, RSNA | 165 of 235 (70%) | 65 of 70 (93%) | 2% |
| COVID-19 | 158 of 234 (68%) | 53 of 76 (70%) | 10% |
| TB missed at Montgomery | – | 2 of 5 | – |
| TB missed at Pakistan | – | 77 of 92 (84%) | – |
| Not TB, New Delhi | 76 of 153 (50%) | 67 of 77 (87%) | 7% |
| Not TB, Montgomery | 3 of 80 (4%) | 9 of 77 (12%) | 85% |
| Healthy, TBX11K | 36 of 400 (9%) | 0 of 364 (0%) | 91% |
| Normal, RSNA | 22 of 206 (11%) | 22 of 184 (12%) | 79% |

- v3 missed no TB film in New Delhi.
- A flag or a label now picks up 98% of the pneumonia patients and 90% of the COVID-19
  patients (94% and 76% with v2.1).
- Sharpening and stronger processing no longer fool it: it calls 0% to 7% of the
  altered healthy films "lung changes", against 9% to 93% before.
- It still cannot tell TB from other lung disease (AUC 0.56), and its cut-off still
  does not suit New Delhi.

`lung_changes_check.py` now trains v3's check. The version that made v2.1's numbers
above is in commit `cf0c942`.

### 10. Are women and men treated alike? (`results_by_sex.py`)

**Why.** Overall results can hide a group for which the model works less well.

**Data.** Of the test sets, only Montgomery and RSNA record sex and age. RSNA has
no TB films, so it shows false alarms only: 4,023 people aged 15 or over, one film
each, without people whose normal film v2.1 was trained on. The backbone has seen
films from RSNA's hospital, so its rates may flatter the model.

| | Women | Men |
|---|---|---|
| TB caught, Montgomery | 16 of 21 (76%, 55-89%) | 27 of 37 (73%, 57-85%) |
| False alarms, Montgomery | 12 of 53 (23%, 13-36%) | 1 of 26 (4%, 1-19%) |
| False alarms, RSNA | **509 of 1,730 (29%, 27-32%)** | **567 of 2,293 (25%, 23-27%)** |
| of whom: normal | 106 of 520 (20%) | 119 of 716 (17%) |
| of whom: pneumonia | 215 of 582 (37%) | 241 of 802 (30%) |
| of whom: other abnormalities | 188 of 628 (30%) | 207 of 775 (27%) |

One person at Montgomery, without TB and flagged, is recorded as "O" and is left out.

- **Women get more false alarms.** Within the same diagnosis and X-ray view, their
  odds of a flag are 1.29 times men's (Cochran-Mantel-Haenszel, p = 0.0006). The
  RSNA films were downloaded in two parts. Keeping them apart gives 1.28
  (p = 0.0009), although the smaller part (707 people) shows no difference alone.
- **The cause is not known.** Breast tissue in front of the lungs is one possible
  reason. It has not been tested.
- **Whether TB is missed more often in women cannot be said** from 21 women.
- **Age makes no clear difference.** TB was caught in 26 of 36 people under 50 and
  17 of 22 from 50 up. RSNA's false alarms are 27% in both groups.
- **For normal films the X-ray view matters more than sex:** v2.1 flags 30% on
  bedside (AP) films, against 9% on standing (PA) ones.

**With v3 the gap is gone.** v3 has trained on RSNA's hospital, so its recipe was
fitted again without that hospital's films and scored on all 4,394 people aged 15 or
over there (`outputs/research/results_by_sex_v3.csv`):

| Flagged as TB, v3's recipe | Women | Men |
|---|---|---|
| RSNA, all without known TB | 1,049 of 1,907 (55%, 53-57%) | 1,390 of 2,487 (56%, 54-58%) |
| of whom: normal | 115 of 693 (17%) | 142 of 907 (16%) |
| of whom: pneumonia | 490 of 582 (84%) | 696 of 803 (87%) |
| of whom: other abnormalities | 444 of 632 (70%) | 552 of 777 (71%) |
| TB caught, Montgomery (v3 itself) | 18 of 21 (86%, 65-95%) | 35 of 37 (95%, 82-99%) |
| False alarms, Montgomery (v3 itself) | 1 of 53 (2%) | 2 of 26 (8%) |

- Within the same diagnosis and view, women's odds of a flag are 0.95 times men's
  (p = 0.52).
- Age makes no clear difference to normal films (17% from 50 up, 15% under 50). The
  view matters less than it did: 20% on bedside films, 13% on standing ones.
- **This also shows the cost of v3's cut-off at a hospital it has not seen:** it
  flags 16% of normal films there, but 86% of the pneumonia films.

**For a new site:** record sex, and report results for women and men separately.

### 11. Can the model do better at hospitals it has not seen? (`unseen_hospital.py`, `rad_dino_probe.py`)

**Why.** v2.1 does well at its training hospitals and much worse elsewhere: AUC
0.85 at Montgomery and 0.69 in New Delhi. Altered training films (experiments 5
and 7) did not close that gap.

**Method.** Five hospital sets hold both TB and other films. Each one is left out
in turn: the recipe is trained on all the others and scored on the one left out.
That gives 1,705 unseen TB films, against 58 at Montgomery alone, so recipes that
differ by a few points can be told apart. Pakistan is not counted, because its two
classes come from different image sources (experiment 2).

**Rule, written down before any new recipe was scored.**

1. The measure is the mean AUC over the five hospitals. A new recipe must beat
   v2.1's by at least 0.01, with the 95% interval of the difference above 0.
2. It may not lose more than 0.01 AUC on the validation films of the training
   hospitals.
3. The best mean wins. Within 0.005 of the best, the simplest recipe wins.
4. Only the winner is scored on the internal test films and on altered films, once.
5. The cut-off is judged as well: set at the other hospitals only, how much TB
   does it find at the one left out?

**Results** (AUC, and specificity where 90% of the TB films are found):

| Recipe | TBX11K | Shenzhen | Kaggle "NLM" | Montgomery | New Delhi | Mean |
|---|---|---|---|---|---|---|
| v2.1's: DenseNet-121 | 0.763, 28% | 0.814, 43% | 0.966, 92% | 0.869, 45% | 0.692, 22% | 0.821, 46% |
| RAD-DINO, one score per film | 0.910, 73% | 0.952, 85% | 0.994, 100% | 0.950, 92% | 0.938, 87% | 0.949, 87% |
| RAD-DINO, part by part | 0.924, 79% | 0.970, 97% | 0.980, 99% | 0.971, 100% | 0.963, 92% | 0.961, 93% |
| **v3: the same, with RSNA's sick films** | 0.933, 81% | 0.970, 97% | 0.981, 99% | 0.970, 100% | 0.960, 90% | **0.963, 93%** |

**What this shows**

- **The network brings most of the gain.** With the same films and one score per
  film, RAD-DINO's features gain 0.128 (0.109 to 0.148) over the DenseNet's.
- **Scoring the lungs part by part** adds another 0.013, and the parts' scores are
  the heatmap.
- **The full step from v2.1's recipe to v3's is 0.142 (0.124 to 0.163).**
- **Other lung disease is still the hard part.** Against TBX11K's healthy films
  alone v3 reaches 0.979 there, against its films with another disease 0.887
  (v2.1's recipe: 0.830 and 0.696).
- **The cut-off carries over better, but not fully.** Aimed at 95% of TB, it finds
  91% to 100% at the hospital left out and flags 1% to 59% of the other films. A new
  site still needs its own calibration.

**What did not clearly help:** a larger input (392 px), the whole film instead of
the lung crop, single patches instead of parts of 2 x 2, training on TBX11K's lesion
boxes, adding the DenseNet's features, and other settings of the classifier.
Compressed copies of the training films did not help with compressed or
photographed films, even at three times the weight.

**Caveats**

- **RSNA's sick films were not part of the plan.** The part-by-part recipe without
  them failed point 2, though only just: 0.0101 below v2.1 on the validation films.
  They were added after that. With them it is 0.0065 below.
- The settings were chosen on the same five hospitals that measure them, so the
  mean may flatter v3 a little. The gain is much larger than that could explain.
- **The five sets include the internal test films** of TBX11K (872) and the Kaggle
  "NLM" portion (115). No model that scored them had trained on them, but they had a
  part in choosing the recipe. Repeated without them (`--without-test-films`,
  `unseen_hospital_without_internal_test.csv`), the comparison gives the same picture:
  the four recipes reach 0.819, 0.948, 0.961 and 0.962, and v3's gain is 0.143 (0.125
  to 0.163).
- Montgomery and New Delhi had been looked at in earlier experiments.
- RAD-DINO learned, without labels, from films of the US hospital that RSNA's films
  come from. None of the sets with TB is on its published list.

**Decision: in the app as v3.** Its results on the internal test films and the
altered films are in the "v3" section above.

### 12. What threshold should a site's own films suggest? (`site_threshold.py`)

**Why.** Until 30 December 2026 the app changed its threshold by itself once 20 TB
films and 20 others were confirmed. It took the highest threshold that found 95% of
those TB films. That finds too few of the next ones (experiment 4).

**Method.** Each of the five hospitals of experiment 11 is left out of training in
turn, and the others set the threshold that the model starts with there. Then films of
that hospital are confirmed, and the app's own function works out a threshold from
them. It is judged on all films of the hospital.

- **Fair:** the confirmed films are a random sample (300 draws).
- **Worst case:** only flagged patients are ever tested for TB, five at a time, and
  somebody accepts every new threshold (20 runs).

**The rule now** (`src/recalibrate.py`)

1. Of the k confirmed TB films, take the r-th lowest score, r = floor((k + 1)(1 - aim)).
   For an aim of 95% that is the lowest of 20 scores, or the second lowest of 40. The
   next TB film reaches it with a chance of at least 95%.
2. Go only half-way there from the model's own threshold for that aim, on the log-odds
   scale. The start is always the model's own threshold, never the one accepted last, so
   repeated changes do not add up.

**Results** (aim 95%, mean of the five hospitals; TB films found, other films flagged):

| Confirmed TB films | none | 20 | 40 | 100 |
|---|---|---|---|---|
| The model's own threshold | 95%, 23% | | | |
| The rule before | | 92%, 16% | 93%, 18% | 94%, 21% |
| **The rule now** | | **95%, 21%** | **95%, 20%** | **95%, 18%** |
| The rule before, TB found in an unlucky draw\* | | 81% | 87% | 90% |
| **The rule now**, the same\* | | 92% | 93% | 93% |

\* One draw in 20 finds less than this.

| Worst case: confirmed TB films | 20 | 40 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| The rule before, TB found | 88% | 87% | 85% | 82% | 80% |
| **The rule now**, TB found | **93%** | **93%** | **92%** | **92%** | **92%** |

**What this shows**

- **The rule now meets its aim, and not only at 95%.** With the fewest films it finds
  85%, 91%, 95% and 97% of TB for aims of 85%, 90%, 95% and 97%.
- **It cannot run away.** In the worst case the rule before loses more TB with every
  round of confirmed films. The rule now stops at 92% (88% at Shenzhen, the lowest).
- **With few films that costs false alarms:** 21% instead of 16% with 20 TB films. With
  100 it is the other way round, 18% instead of 21%.
- **A threshold of its own does not help every site.** With the model in the app and 20
  confirmed TB films, false alarms in New Delhi fall from 50% to 36%, and 98% of TB is
  found instead of 100%. At Montgomery they rise from 4% to 12%, for 92% of TB instead of
  91%. That is one reason why the app only shows what a suggestion would change.

**Caveats**

- Half-way was the first step tried, but on the same five hospitals, which had also
  helped to choose v3. The numbers may flatter the rule a little.
- Two other rules were dropped: a step that grows with the number of films (84% of TB
  found in the worst case), and a threshold that never goes above the model's own (safe,
  but no fewer false alarms).
- A hospital's films stand for its patients here, and every confirmed outcome is right.

**Decision: in the app since 30 December 2026.** The app suggests the threshold, and a
person accepts it.

## Dataset (v1)

[`tawsifurrahman/tuberculosis-tb-chest-xray-dataset`](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset)
on Kaggle (downloads anonymously via `kagglehub`, no API key needed) —
4,200 512x512 PNG chest X-rays (3,500 Normal / 700 TB), assembled by Rahman
et al. (Qatar University / Dhaka University / Malaysia) from the NLM
Shenzhen set, the Belarus set, and the RSNA (Radiological Society of North
America) set. The 2,800 NIAID TB portal films described in the dataset's
own notes need a signed data-sharing agreement and are not in this
download. The NLM's own direct-download mirrors (Shenzhen/Montgomery) were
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
Normal / 58 TB, with its own clinical-reading labels) is a fourth source that
is **not** part of any of the three sources in the classifier's training data
(Belarus, RSNA, NLM Shenzhen) — it just happens to already be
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
  **train-split-only** rows. Since the combined Kaggle dataset lists NLM as
  one of its 3 source sets, a perceptual-hash dedup check was run first. It
  flagged 565 of the 662 Shenzhen images as near-duplicates and excluded
  them, so only **97 images** (52 Normal / 45 TB) got added
  (`data/processed/manifest.csv`: 4,200 → 4,297; original preserved as
  `manifest_pre_shenzhen.csv`).
  **Correction (20 December 2026): those 565 were false matches.** 276 of
  them had been matched to a film with the opposite TB label, and the 8x8
  hash is too coarse to tell similar chest X-rays apart. Comparing 64x64
  thumbnails of all 662 images with the Kaggle release found no copies
  (highest correlation 0.945, against about 1.000 for resized copies used
  as a control). So 565 usable Shenzhen images were left out of training by
  mistake, and the Kaggle films labelled "NLM" do not appear to come from
  this Shenzhen set. The results below are still those of the model trained
  with the 97 images. A free, larger, TB-labeled dataset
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

#### Confidence intervals on the Montgomery numbers

`src.eval_cross_source` now reports stratified-bootstrap 95% CIs (1,000
replicates; `--n-boot` to change) and best-case operating points. With only
58 TB cases the intervals are wide:

| Model | Cross-source AUC (95% CI) | Sens @ tuned threshold (95% CI) | Spec / flagged fraction at 90% sens* | Spec / flagged fraction at 95% sens* |
|---|---|---|---|---|
| Pre-lung-crop baseline | 0.769 (0.681-0.853) | 1.7% (0.0-5.2%) | 33.8% / 76.8% | 12.5% / 91.3% |
| Lung-crop only | 0.715 (0.622-0.797) | 3.4% (0.0-8.6%) | 18.8% / 85.5% | 10.0% / 92.8% |
| Lung-crop + augmentation + Shenzhen | **0.834 (0.759-0.896)** | 13.8% (5.2-24.1%) | 56.2% / 63.8% | 27.5% / 82.6% |

\*Threshold tuned on the same Montgomery set it is measured on, so these are
best-case figures, not what a new site would see.

What this changes in the reading above: the pre-lung-crop vs lung-crop-only
gap (0.769 vs 0.715) is well inside the overlapping intervals, so neither is
meaningfully better. The augmented model's AUC interval overlaps both, but
its point estimate is higher and its operating points are better; with this
holdout size that is suggestive, not proven. Even at 90% sensitivity it
flags about 64% of all films, so it is still far from a useful triage queue.

#### Second external source: Pakistan hospital set (3,008 images)

`scripts/download_pakistan_data.py` + `scripts/prep_pakistan_eval.py` fetch
the Mendeley "Dataset of Tuberculosis Chest X-rays Images" (CC BY 4.0, no
login; 2,494 TB / 514 Normal) as a held-out evaluation set. It has ~43x
Montgomery's TB cases, so intervals are tight. Caveats: images are 256x256
JPEGs (vs 512x512 PNG training data), and the Normal files are named
"others (N)", so "Normal" may mean "not TB". The set is 83% TB, so the
flagged fraction is naturally high; specificity is the number to read.

| Model | AUC (95% CI) | Sens / spec @ tuned threshold | Spec at 90% sens* | Spec at 95% sens* |
|---|---|---|---|---|
| Pre-lung-crop baseline | 0.904 (0.893-0.915) | 99.8% / 0.8% | 68.7% | 37.2% |
| Lung-crop only | 0.911 (0.897-0.924) | 97.5% / 53.7% | 72.2% | 60.3% |
| Lung-crop + augmentation + Shenzhen | **0.935 (0.926-0.943)** | 87.1% / 89.5% | 80.5% | 44.4% |

\*Threshold tuned on this same set, so best-case.

Readings: (1) the augmented model ranks best on both external sources, and
here its interval does not overlap the other two, so that ordering is
supported. (2) Transfer is much better than on Montgomery (AUC 0.90-0.94 vs
0.72-0.83), and the augmented model's own tuned threshold lands at a sensible
operating point (87% sens / 90% spec) instead of collapsing, but the other two
thresholds behave very differently here (flag nearly everything, or half),
which shows threshold transfer is unpredictable and per-site recalibration
is still needed. (3) Do not average these into one claim: Montgomery is
small and its "Normal" is clinically read; this set is large but its label
provenance is weaker.

> **Later finding: the two classes in this set come from different image
> sources, so its AUC partly measures source, not TB.** Looking at the films
> (December 2026), the 514 "Normal" films are uniform clean digital images
> with identical framing. The TB films are a mix of photographed and
> digitised films, many with handwritten annotations and dates. All 514
> normals are exactly 256x256, while 124 TB films are not. A linear probe
> trained only on TBX11K ranks this set *below chance* (AUC 0.381), and one
> trained only on the Kaggle set (where TB films are digitised Belarus films
> and normals clean RSNA digital films) gets 0.888. A disease detector cannot
> be anti-correlated with TB; a source detector can. So the 0.935 above
> partly rewards having learned the same "old film = TB" shortcut that the
> Kaggle data teaches. Montgomery, where both classes come from one scanner,
> is the cleaner external test. This set is still reported, with that caveat.

## Setup

Needs Python 3.11 or newer: Python 3.10 no longer gets security updates, and
neither does Pillow for it. The project has its own environment, so its packages
do not mix with those of other projects.

```bash
py -3.14 -m venv .venv            # macOS, Linux: python3 -m venv .venv
.venv\Scripts\activate            # macOS, Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py   # caches the dataset via kagglehub, writes data/raw/dataset_path.json
python scripts/prep_data.py       # builds a stratified train/val/test manifest at data/processed/manifest.csv

# Lung-field segmentation model (optional but on by default in src.train / src.infer):
python scripts/download_segmentation_data.py   # caches Shenzhen + Montgomery mask data
python scripts/prep_segmentation_data.py        # builds data/processed/segmentation_manifest.csv
python -m src.train_segmentation --epochs 10    # trains the U-Net, saves models/segmentation_model.pt

python -m src.train --epochs 10   # v1: fine-tunes DenseNet121 (lung-cropped input), saves models/best_model.pt + models/config.json
# python -m src.train --epochs 10 --no-lung-crop   # to train on raw border-crop + CLAHE input instead

# Cross-source generalization check (uses the segmentation download above; no separate download):
python scripts/prep_montgomery_eval.py           # builds data/processed/montgomery_eval_manifest.csv
python -m src.eval_cross_source --manifest data/processed/montgomery_eval_manifest.csv
python -m src.eval_cross_source --manifest data/processed/montgomery_eval_manifest.csv --recalibrate

# Optional: fold in more source-diverse training data (dedup-checked against manifest.csv):
python scripts/add_shenzhen_training_data.py
```

**v3 model (the current one).** See "v3" above for what this does and why. CPU-only
is fine. The slow step is making RAD-DINO's features once, about 4 hours on 8 cores.
It needs the films of v2 and RSNA's.

```bash
python scripts/download_tbx11k_data.py        # TBX11K (8,399 films incl. 3,800 sick-but-not-TB), anonymous kagglehub
python scripts/prep_pakistan_eval.py          # external test set (if not already built)
python scripts/download_dadb_data.py          # DA/DB, New Delhi (278 films, ~2.2 GB), anonymous kagglehub
python scripts/prep_dadb_eval.py              # external test set: DICOM -> PNG, data/processed/dadb_eval_manifest.csv
python scripts/download_pneumonia_covid_data.py covidchest covid_ar rsna_sample rsna_train   # ~5 GB
python scripts/download_silicosis_data.py     # with the line above: training films, and test films for the second check
python scripts/build_training_manifest.py     # data/processed/manifest_v3.csv, and v2's manifest_v2.csv

python scripts/rad_dino_probe.py features     # downloads RAD-DINO (346 MB) and checks it; can be stopped and resumed
python scripts/rad_dino_probe.py fit          # models/candidates/rad_dino
python scripts/evaluate_model.py --ckpt-dir models/candidates/rad_dino --out outputs/eval/rad_dino.json

# put it into service, then fit the two checks beside it
python scripts/deploy_model.py --candidate models/candidates/rad_dino \
    --report outputs/eval/rad_dino.json --previous-report outputs/eval/cxr_probe_lowres.json \
    --version "v3 · RAD-DINO, part by part · Dec 2026" --previous-tag v2.1
python scripts/fit_ood.py --manifest data/processed/manifest_v3.csv --n-fit 2000 --n-eval 400
python scripts/research/covid_pneumonia_check.py       # these two list the second check's test films
python scripts/research/silicosis_check.py
python scripts/research/lung_changes_check.py --save   # models/lung_changes.json
# restart the backend; the worklist offers to re-score cases scored by the old model
```

**v2 and v2.1 (earlier models).** See "v2 and v2.1" above. The slow step is the
one-off lung-crop cache. The films are the same, without RSNA's.

```bash
bash scripts/run_v2_pipeline.sh               # cache -> leakage check -> probe -> fine-tune -> evaluate -> compare

# then put the chosen candidate (highest validation AUC) into service:
python scripts/deploy_model.py --candidate models/candidates/cxr_probe \
    --report outputs/eval/cxr_probe.json --previous-report outputs/eval/live.json \
    --version "v2 · CXR DenseNet-121 · Dec 2026" --previous-tag v1
python scripts/fit_ood.py --manifest data/processed/manifest_v2.csv \
    --cache-dir data/cache/lungcrop_clahe_224 --n-fit 2000 --n-eval 400
# then restart the backend

# v2.1: the same probe refitted with 256-px copies of 2,000 training films
python scripts/linear_probe.py --arch densenet121_cxr --manifest data/processed/manifest_v2.csv \
    --cache-dir data/cache/lungcrop_clahe_224 --lowres-copies 1000 --out models/candidates/cxr_probe_lowres
python scripts/evaluate_model.py --ckpt-dir models/candidates/cxr_probe_lowres --out outputs/eval/cxr_probe_lowres.json
python scripts/deploy_model.py --candidate models/candidates/cxr_probe_lowres \
    --report outputs/eval/cxr_probe_lowres.json --previous-report outputs/eval/cxr_probe.json \
    --version "v2.1 · CXR DenseNet-121, resolution-robust · Dec 2026" --previous-tag v2
# then fit_ood.py as above and restart the backend

# research 7: sharpened copies too, weighted to the training films' TB share (not deployed)
python scripts/linear_probe.py --arch densenet121_cxr --manifest data/processed/manifest_v2.csv \
    --cache-dir data/cache/lungcrop_clahe_224 --lowres-copies 1000 --sharp-copies 1000 \
    --match-prevalence --out models/candidates/cxr_probe_sharp_pm
python scripts/evaluate_model.py --ckpt-dir models/candidates/cxr_probe_sharp_pm --out outputs/eval/cxr_probe_sharp_pm.json
python scripts/research/sharpness_stress.py     # the selection rule's stress films
python scripts/research/dadb_machine_check.py   # is sharpness why DB is over-flagged? (no)
```

The individual steps (`src.preprocess_cache`, `scripts/check_split_overlap.py`,
`scripts/linear_probe.py`, `src.train --init-from ... --freeze-until denseblock4`,
`scripts/evaluate_model.py`, `scripts/compare_models.py`) are listed with their
arguments in `scripts/run_v2_pipeline.sh`.

## Usage

**Single-image triage (CLI):**
```bash
python -m src.infer --image path/to/xray.png
```
Prints the TB probability, the triage flag, and saves the heatmap over the film
next to the input image.

**Interactive demo (Streamlit):**
```bash
streamlit run app/streamlit_app.py
```
Upload an X-ray, see the flag decision and the heatmap side by side. Only
this computer can open the demo (`.streamlit/config.toml`), and uploads stay in
memory.

**Web app (reading worklist: FastAPI backend + React/TypeScript frontend):**

The main way to use the model. It is a reading worklist rather than a one-shot
demo: films are received, scored in the background, ranked, read and signed
off, and the whole history stays available for audit and for tuning the
threshold to the site.

```bash
# terminal 1 - backend (needs models/best_model.pt + models/config.json, see Setup above)
pip install -r requirements.txt -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000

# terminal 2 - frontend
cd frontend
npm install
npm run dev   # http://localhost:5173, proxies /api to localhost:8000 (override with API_URL)
```

Or build the frontend once and serve everything from one process:

```bash
(cd frontend && npm install && npm run build)
uvicorn backend.main:app --port 8000      # app + API at http://localhost:8000
```

Set `TRIAGE_DATA_DIR` to keep the worklist somewhere other than `data/`
(for example a separate sandbox for training or demos).

#### Screens

- **Worklist** (`#/worklist`): the reading queue. Drag films or whole folders
  anywhere onto the window (PNG, JPEG or DICOM). A DICOM file needs no `.dcm` in
  its name, because PACS exports often leave it out. Films the app refuses are all
  named in a message that stays until it is closed. The others show as "Scoring" and
  move into place as the background worker finishes them. A film that could not be
  scored goes to the top of *To review*, for a reader to judge without a score.
  Filters: *To review*, *Priority*, *Done*, *All*. Sort by score or by arrival.
  Each case shows the score against the threshold, why it is ranked where it is
  (Priority, Borderline, Unfamiliar image, Check image quality) and the DICOM study
  details. Films that are not flagged can also carry a "Lung changes" label (see
  "Second check" below), which does not move them in the queue. The viewer has
  wheel zoom about the cursor, drag to pan, an adjustable heatmap registered on
  the full film, invert, brightness/contrast, and an inset of the exact lung crop
  the model saw. The reviewer records **TB** or
  **Not TB** plus a note. That signs the case off and moves to the next one.
  Keyboard: `J`/`K` move, `T`/`N` review, `H` heatmap, `I` invert, `M` model
  view, `0` fit, `/` search, `U` upload.
  An empty worklist offers 12 sample films, 5 with TB and 7 without. They are the
  first ones of the external Montgomery set, whatever the model makes of them: v3
  misses one of the five and flags one of the seven.
- **Dashboard** (`#/dashboard`): priority films waiting and the oldest one's age,
  films received today, median time from arrival to sign-off (priority vs
  routine), agreement with reviewers. Charts: 30-day volume (routine vs
  priority) and the score distribution coloured by reviewer outcome with the
  threshold marked. Both have a table view. Also the suggested threshold, drift and a
  backlog forecast. If the active threshold flags more than half of all films, a
  warning says that triage is doing little at this site.
- **Calibration** (`#/calibration`): the active threshold, where it came from and
  who accepted it. A suggested threshold appears beside it, with the confirmed films
  and the waiting films that each of the two flags. It is used only when someone
  accepts it. Also site calibration from uploaded films, reviewer name, CSV export,
  re-score everything with the current model, and remove sample films.
- **Model card** (`#/model`): intended use, how it works, measured performance
  with 95% confidence intervals on the internal test split and on each external
  site, flag rates per subgroup, results of the second check, training data, and
  known limitations. Read from `models/model_card.json`, which training writes,
  and `models/lung_changes.json`.

#### Second check: lung changes

The TB model flags about 70% of pneumonia and COVID-19 films. Without a mark, the
rest would look like any other film in the routine queue. So a second classifier
(`src/lung_changes.py`) labels films that are not flagged as TB but do not look
healthy. "Research", experiment 9, says how often it is right and where it fails.

- It works on the image features the TB model already computes. It never changes
  a TB score, flag or threshold.
- Its answer is stored for every film, so the label follows when the TB
  threshold changes.
- `models/lung_changes.json` holds its weights, its test results and the network
  they belong to. Without that file, or with another network in service, the app
  shows no labels.
- Films scored before it was added have no answer yet. The worklist offers to
  re-score them.
- The command line tool and the Streamlit demo do not show it.

#### Data the app stores

Unlike the earlier demo, the worklist **stores images**, because a reader has
to be able to reopen a case:

- `data/worklist.db` (SQLite): one row per case, holding the score, the threshold
  and flag at scoring time, quality/OOD results, the second check's answer, the
  review label, note, reviewer and timestamps, and the model version that scored it.
- `data/cases/<id>/`: the film as received (8-bit grayscale PNG, longest side
  capped at 2048 px), the heatmap and the model's input crop.
- `data/settings.json`: the threshold somebody accepted, with when and by whom, and
  the scores of uploaded films whose suggestion is still open. No films or names of
  patients.

From DICOM only patient ID, accession number, study date, modality, view,
sex and age are kept. **Patient names are never read.** All of this is local
files with no access control. Before using the app with real patient data,
put it behind your organisation's authentication, encrypt the disk and set a
retention policy. Deleting a case removes its row and its image folder.

#### Security

The app has no login. Started as above, only programs on the same computer can
reach it. That includes the browser, so the app guards itself against other
websites that are open there:

- It answers only to the names `localhost`, `127.0.0.1` and `::1`. A website
  cannot read films by pointing a name of its own at this computer.
- It refuses uploads, reviews, deletions and threshold changes that come from
  another website, and it cannot be shown inside another page.
- Films and worklists stay out of the browser's cache on disk.
- It opens only PNG, JPEG and DICOM files, up to 200 MB and 80 million pixels.
  It refuses deflated DICOM files, because they can unpack to any size.
- In the CSV export, an apostrophe goes before text that a spreadsheet would run
  as a formula.

To let other computers use it, put a proxy with a login in front of it and set
`TRIAGE_ALLOWED_HOSTS` to the name people will open, such as
`triage.clinic.local` (separate several with commas). That setting is not a
login. Do not start the app with `--host 0.0.0.0`: everyone on the network could
then read and change the worklist.

New problems are found in packages all the time. To check:

```bash
pip install pip-audit && pip-audit --local
(cd frontend && npm audit)
```

On 23 December 2026 one known problem was left, in a part of Pillow that this
project does not use (`ImageMath`, CVE-2026-137940). It had no fix yet.

#### Trust, adaptation and learning from use

These features address the finding above that thresholds and scores do not
transfer between sites:

- **A threshold of the site's own** (`src/recalibrate.py`): films with a known
  outcome suggest one. They come from the worklist, where every sign-off is a label,
  or from films uploaded on the Calibration page. Either way it takes at least 20
  confirmed TB and 20 confirmed normal films, and 33 TB films to aim at 97% of TB.
  Sample films never count. The network weights are not updated.
- **The app never changes its threshold by itself.** A person compares the suggested
  one with the one in use and accepts it (`PUT /api/threshold`). If newly confirmed
  films have changed the number in the meantime, the app refuses and shows the new one.
  After a change of model it goes back to the model's own threshold until someone
  accepts another.
- **How the threshold is worked out**, and how well that does: experiment 12. Until
  30 December 2026 the app used another rule and applied it by itself. Repeat a site
  calibration from before then.
- **What is missing from the films is missing from the suggestion.** If only flagged
  patients are tested for TB, the ones the app missed never show up, and the suggested
  threshold is too high. The page says so whenever it suggests a higher one.
- **Drift monitor**: re-flags the latest 50 films and the 50 before them at
  the *current* threshold from their stored scores and alerts on a shift of 15
  points or more. Because both windows use one threshold, a threshold change
  isn't mistaken for a change in the incoming films.
- **Arrival and backlog forecast**: a weekday-pattern forecast of films/day from
  the log (after 7 days of use). It feeds a simple 30-day queue model that
  compares first-come-first-served reading with triaged reading, and says so
  when priority films alone exceed reading capacity.
- **Input checks** (`src/quality.py`, `src/image_io.py`): films under 512 px
  on the short side (they are often compressed too, and the model over-calls TB on
  those; see "Research"),
  near-blank and strongly coloured images; DICOM that is not CR/DX, not CHEST,
  or a lateral view; scores close to the threshold ("Borderline").
- **Out-of-distribution detector** (`src/ood.py`, `scripts/fit_ood.py`):
  Mahalanobis distance of the network's features of the whole film from the
  training distribution, thresholded at the 99th percentile of held-out
  in-distribution films. Measured for v3 (`outputs/fit_ood_v3_log.txt`): it
  flags 0.8% of in-distribution test films. Uniform noise, a colour gradient,
  stripes, a grey square in a black frame and plain grey or white pictures land
  at distances of 91-177 against a threshold of 50, so all six are flagged. It is
  mainly a "this is not a chest X-ray" guard. It flags 5% of Pakistan films, 3% of
  Montgomery films and 1% of New Delhi films, so it says little about a new
  hospital; site calibration and the drift monitor are for that. Refit it
  whenever the model changes (`fit_ood.py`; `deploy_model.py` retires stale
  statistics). Without `models/ood_stats.npz` the app simply omits the badge.

## Project layout

```
scripts/download_data.py              # kagglehub dataset download
scripts/prep_data.py                  # builds data/processed/manifest.csv (stratified split)
scripts/download_segmentation_data.py # Shenzhen + Montgomery lung-mask data download
scripts/prep_segmentation_data.py     # builds data/processed/segmentation_manifest.csv
scripts/prep_montgomery_eval.py       # builds data/processed/montgomery_eval_manifest.csv (cross-source holdout)
scripts/add_shenzhen_training_data.py # dedup-merges raw Shenzhen images into manifest.csv (train split only)
scripts/download_tbx11k_data.py       # TBX11K download (v2 training data)
scripts/download_dadb_data.py         # DA/DB download (New Delhi, two machines; external test set)
scripts/prep_dadb_eval.py             # builds data/processed/dadb_eval_manifest.csv (DB DICOMs -> PNG)
scripts/download_pneumonia_covid_data.py # open COVID-19 and pneumonia films (experiment 9; the RSNA ones also train the app's second check)
scripts/download_silicosis_data.py    # open silicosis films listed in data/processed/silicosis_films.csv (safety test and trial only)
scripts/build_training_manifest.py    # builds data/processed/manifest_v2.csv and manifest_v3.csv (training/val/test)
scripts/rad_dino_probe.py             # v3: makes RAD-DINO's features, then fits the part-by-part TB classifier
scripts/linear_probe.py               # v2, v2.1: logistic regression on frozen backbone features, folded into a checkpoint
scripts/evaluate_model.py             # scores a checkpoint on the internal test split + external sites, with CIs
scripts/run_v2_pipeline.sh            # the whole v2 training run
scripts/fit_ood.py                    # fits models/ood_stats.npz for the deployed checkpoint
scripts/check_split_overlap.py        # finds val/test films that duplicate a training film (lung-crop matching)
scripts/compare_models.py             # side-by-side AUCs (pooled, within-source, external) from saved probabilities
scripts/deploy_model.py               # swaps in a candidate, keeps the old one, writes model cards, retires OOD stats
scripts/research/                     # experiments behind the "Research" section (outputs in outputs/research/):
  unseen_hospital.py                  #   how well does a recipe find TB at a hospital it has never seen? (led to v3)
  heatmap_localization.py             #   heatmap peak vs TBX11K radiologist lesion boxes
  label_leakage.py                    #   label predictable from film corners/frame? model AUC with corners matched
  shortcut_stress.py                  #   score change under compression, writing, markers, borders, photographing
  resolution_curve.py                 #   score drift as films shrink below training resolution
  site_adaptation.py                  #   local threshold vs local correction vs local-only model, by films per class
  site_threshold.py                   #   does the threshold that a site's own films suggest find the TB it aims for?
  source_mix_probe.py                 #   probe refitted on other training mixes / with low-resolution copies
  sharpness_by_class.py               #   are TB films sharper/softer than non-TB films within each training source?
  sharpness_stress.py                 #   every probe on sharpened / processed / 256-px validation films (selection rule)
  dadb_machine_check.py               #   New Delhi "DB" films blurred and re-mapped: what drives the false alarms?
  silicosis_check.py                  #   how often is silicosis flagged as TB?
  silicosis_pilot.py                  #   trial: can the open silicosis films train a detector? (not in the app)
  covid_pneumonia_check.py            #   how often are COVID-19 and pneumonia flagged as TB?
  other_lung_disease_trial.py         #   trial: a third answer, "other lung disease", next to TB and healthy (not in the app)
  results_by_sex.py                   #   are women and men, and younger and older people, treated alike?
  lung_changes_check.py               #   trains and tests the app's second check, "lung changes" or healthy (--save writes models/lung_changes.json)
src/preprocess_cache.py    # one-off cache of lung crops, so training reads small PNGs
src/evaluation.py          # AUC/sensitivity/specificity with bootstrap CIs, operating points, subgroup flag rates
src/image_io.py            # PNG/JPEG/DICOM loading (VOI LUT, MONOCHROME1), DICOM metadata without patient names
src/film_transforms.py     # machine-style film changes (shrink, unsharp, processed look) for training copies and stress tests
src/worklist.py            # SQLite case store behind the web app (receiving -> queued -> processing -> done)
src/dataset.py             # PyTorch Dataset + transforms (border-crop, CLAHE, optional lung-crop)
src/lung_crop.py            # loads the segmentation U-Net, crops images to their lung bounding box
src/segmentation_model.py    # U-Net for lung-field segmentation
src/segmentation_dataset.py   # PyTorch Dataset for paired image/lung-mask training data
src/train_segmentation.py      # trains the segmentation U-Net, saves models/segmentation_model.pt
src/model.py                     # builds the networks: RAD-DINO, DenseNet121 (ImageNet or chest-X-ray pretrained), ResNet18
src/rad_dino.py                   # v3's network: RAD-DINO in plain torch, and the part-by-part TB classifier on top
src/train.py                      # training loop, class-weighted loss, threshold tuning, test-set report
src/eval_cross_source.py           # evaluates a trained classifier on an out-of-source holdout manifest
src/gradcam.py                     # heatmaps: the parts' TB scores for v3, Grad-CAM for the DenseNets
src/infer.py                        # single-image inference CLI
src/quality.py, src/ood.py          # input-quality checks, feature-space OOD detector
src/lung_changes.py                 # second check: labels films that are not flagged as TB but do not look healthy
src/recalibrate.py                  # the threshold that a site's own confirmed films suggest
src/feedback_store.py, src/insights.py # reviewer-feedback log; agreement with reviewers, drift, volume forecast
backend/main.py, frontend/          # FastAPI worklist API + background scorer, React/TypeScript app
app/streamlit_app.py                 # interactive triage demo
models/                               # best_model.pt + config.json, lung_changes.json, segmentation_model.pt + segmentation_config.json
outputs/                               # training history, evaluation reports, research results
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
so they stay isolated from that binary artifact. The full suite takes about
three minutes on a laptop.

This is unit/integration coverage for the *code*, not clinical validation of
the *model* — see the dataset limitations section above for what that would
still require.
