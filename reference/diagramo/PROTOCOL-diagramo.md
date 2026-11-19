# Protocol — fixed before any DiaGraMo model was evaluated (2026-09-16)

Everything below was decided after inspecting file structure, metadata and signal ranges, but
before fitting any classifier or looking at any class-conditional statistic.

## 1. Cohort and labels

- Label: `group` in `cognitiveTestCSV2data_cleaned.csv` (1 = handwriting disabilities, `HD`;
  0 = typical handwriting development, `TD`).
- Participants kept: `flag_to_omit_total == 0`, `group` in {0, 1}, first row per ID, and at least
  one SVC recording. Result: **273 children, 156 HD / 117 TD, 3,796 recordings**.
- SVC files of IDs absent from the cognitive table (HK01506, HK01509, HK01510, HK01511, HK03503,
  NA03502) are excluded.
- Recordings listed in `info/distorted_data.xlsx` are **kept**. Their labels (extra content,
  spiral connection, incorrect direction…) describe how a child performed the task and may be
  related to the diagnosis; removing them could bias the comparison.

## 2. Tasks

Tasks 3/4 (dictation) and 15/16 (copy) are grade-3 and grade-4 versions of the same task
(checked against `class`), so each child has at most one recording per slot. Fourteen slots:

| slot | task | slot | task |
|---|---|---|---|
| 1 | RCFT recognition | 8 | lower loops, fast |
| 2 | RCFT recall | 9 | rainbow, fast |
| 3 | dictation (3 or 4) | 10 | combined loops, fast |
| 4 | big spiral, fast | 11 | small spiral, precise |
| 5 | small spiral, fast | 12 | lower loops, precise |
| 6 | saw, fast | 13 | combined loops, precise |
| 7 | upper loops, fast | 14 | copy (15 or 16) |

Task sets for the method comparison (Experiment 3), fixed by task type because DiaGraMo has no
literature-fixed subset comparable to PaHaW's *l/le/les*:
- `all14` (**primary**),
- `graphomotor` = slots 4–13,
- `writing_drawing` = slots 1, 2, 3, 14.

## 3. Signal conversion

SVC columns are `x, y, time_s, pen_status, azimuth_deg, tilt_deg, pressure` (order of the
dataset authors' `handwriting-sample` 1.0.6 reader; confirmed by x spanning up to 348 mm on the
344 mm-wide Cintiq 16). They are converted to the PaHaW convention used by the unchanged
renderers: `y, x, time_ms, state, azimuth_tenths_deg, altitude, pressure`.

Consecutive samples with identical timestamps (pen-down onsets repeat position with an updated
pressure) are collapsed to the last sample. The PaHaW renderer rejects non-positive time steps;
collapsing is the minimal fix and is counted in the audit.

## 4. Representation and descriptor — unchanged from the paper

512×512 canvas, 20 px margin, contact-only segments, 4 px width, 3× supersampling + Lanczos,
within-recording p05/p95 normalization, channel range 30–220, log1p speed, circular azimuth
centering. Nine encodings: static, S, P, A, Z, SPA, SPZ, SAZ, PAZ. LPQ-RGB 768-D (64 px, 5×5).

Known consequence, accepted rather than tuned: dictation and copy are wide multi-line texts and
are strongly reduced by fitting to a square canvas.

## 5. Validation — unchanged

5 repeats × 5 participant-stratified outer folds, 3 inner folds, master seed 20260907; same SVM
grid (linear C ∈ {0.01…100}, RBF C ∈ {0.1…100} × γ ∈ {scale, 1e-4, 1e-3, 1e-2}), balanced class
weights, inner macro F1. Primary metric macro F1. Participant fusion = majority vote over
available tasks (ties → HD) unless stated otherwise.

## 6. Experiments

**E1 — encodings.** Independent nested SVM per encoding and task. Endpoints: task-mean macro F1
over 14 tasks; participant majority vote over 14 tasks.

**E2 — training-only selection and spatial controls.** Same design as
`nested-selection-controls-v1`: global encoding chosen inside training (policies `static`,
`auth9`, `auth8`), meta-OOF selection of the fusion rule, circular-shift and joint-permutation
controls with seeds 20260909–20260911. Family: auth9 vs static, auth8 vs static, auth8 vs each
control (task-mean endpoint). Holm correction.

**E3 — competitive pipelines.** Same four methods as `competitive-task-subset-v1`: LPQ static,
LPQ training-selected encoding, 83 kinematic/pressure features + SVM, frozen ImageNet ResNet18
(512-D) + L2 logistic head. Primary endpoint: participant macro F1 after majority fusion over
`all14`. Six pairwise contrasts, Holm.

**E4 — neural networks (new for this study).**
- `SmallHandwritingCNN` from scratch, configuration identical to `cnn-v1`, per task.
- ResNet18 ImageNet weights, **fine-tuned end-to-end**, 224 px, AdamW lr 1e-4, weight decay 1e-4,
  batch 16, same augmentation as `cnn-v1`, epoch selection on the first inner fold (max 30,
  min 6, patience 6), refit on the whole outer training set for the selected number of epochs.
- Inputs: **SAZ** (fixed a priori because it was the encoding selected on PaHaW; no DiaGraMo
  result is used to choose it) and **static** as control.
- Endpoints as in E1. Contrasts: each network SAZ vs static; CNNs vs LPQ-SVM (SAZ and static).

## 7. Statistics

Diagnosis-stratified participant bootstrap (10,000) for intervals; participant-wise paired
randomization (10,000) for contrasts, keeping all repeats and tasks of a participant together;
Holm within each declared family.

## 8. Reference point, not a like-for-like comparison

The only published DiaGraMo classifier we found (arXiv 2607.09826) reports accuracy 85.3%,
F1 85.2%, AUC 90.8% on 258 children with all 14 tasks, six-fold subject-independent CV. Different
cohort filter, folds and metric definitions: reported for context only.

---

# Addendum A — follow-up screening (fixed 2026-09-16, before any follow-up model was fitted)

Motivation (from `RESULTS.md`): frozen ImageNet ResNet18 features of minimaps were the best image
pipeline (participant macro F1 0.712); LPQ and CNNs trained on DiaGraMo were weaker. The
follow-up therefore keeps that single pipeline and varies only the three factors suspected to
limit it. Everything else (cohort, 14 slots, 5 × 5 outer splits, 3 training-only tuning folds from
`e2_nested_selection/selection_plan.json`, nine encodings, colour normalization) is unchanged.

## A1. Rendering variants

| id | canvas geometry | stroke width at 512 px | ResNet input |
|---|---|---|---|
| V0 | fitted per recording (original) | 4 px | foreground crop + square pad → 224 (original) |
| V1 | fitted per recording | **8 px** | foreground crop + square pad → 224 |
| V2 | **fixed physical scale per task** | 4 px | whole canvas → 224, no crop |
| V3 | fixed physical scale per task | 8 px | whole canvas → 224, no crop |

Fixed scale: for each task slot, px/mm = 472 / p99 of the recordings' larger contact extent
(label-free, computed on all recordings of that slot); each recording's contact bounding box is
centred on the canvas; anything outside the canvas is clipped and counted. Absolute size is thus
preserved within a task. Width 8 px is the "slightly thicker stroke": dictation/copy strokes
currently shrink to ~1 px at the 224 px network input.

## A2. Classifier and fusion (frozen ResNet18 512-D features)

- **F1 majority** — per-task L2 logistic (C ∈ {1e-4 … 100}), one global encoding chosen by mean
  inner macro F1 across tasks; participant = majority of task labels (ties → HD). This is E3's
  `resnet18_transfer` and is the reference.
- **F2 probability mean** — same task models; participant = mean predicted probability ≥ 0.5.
- **F3 early fusion** — one vector per child: the 14 task feature vectors concatenated
  (14 × 512); missing tasks imputed with the training mean; standardization + balanced L2
  logistic, C tuned on the inner folds; encoding chosen by inner macro F1.
- Reference only: kinematic early fusion (14 × 83 features, same F3 recipe).

## A3. Choosing "the best experiment"

The 4 variants × 3 fusions = 12 configurations are screened. The configuration to continue with is
chosen **inside each outer training set** by the highest inner participant macro F1 (F1/F2: inner
folds of the per-task models fused per child; F3: inner folds of the child-level model), so the
reported estimate of "select the best configuration" is not optimistic. Screening results for all
12 configurations are reported descriptively; one family of contrasts against the reference
(V0-F1): the nested-selected configuration, V0-F2, V0-F3, V1-F1, V2-F1 — Holm.

Also computed from saved predictions without refitting: probability-mean fusion for the fine-tuned
ResNet18 of E4.

**Stop rule for the thicker stroke:** if V1 and V3 are not above V0 and V2 respectively in F1 and F3
screening, width 8 px is dropped from the recommendation.

---

# Addendum B — confirmation of the screened winner (fixed 2026-09-16, after Addendum A results)

Addendum A screened 12 configurations on the same outer splits used to report them, so the best
one is optimistically estimated. The winner, **V3 (fixed physical scale per task + 8 px stroke) with
frozen ResNet18 features**, is re-evaluated on **new outer and tuning splits** (master seeds
20261016 for `build_splits`, 20261017 for the selection plan; same 5 × 5 × 3 design). Same children,
so this checks split sensitivity, not external validity.

Arms: V0 majority (reference, = E3 pipeline), V3 majority, V3 early fusion (**primary**),
kinematic early fusion, and V3 + kinematic early fusion (per-recording ResNet18 and kinematic
features concatenated before the per-child concatenation; secondary). Primary contrast: V3 early
fusion − V0 majority; family of four contrasts against V0 majority, Holm.

---

# Addendum C — replication of arXiv 2607.09826 and minimaps under its protocol (2026-09-16)

## C1. What the paper specifies (and what it does not)

Specified: `clean_data` merged JSON files; participants with all 14 tasks (258); seven signals;
74 hand-crafted features per task in eleven categories with fixed counts (velocity 8,
acceleration 6, jerk 3, velocity peaks 3, pen lifts 3, pressure 8, pen orientation 4,
spatial/temporal trajectory 8, curvature 2, entropy/skewness/kurtosis 10, FFT/RMS 19),
concatenated over the 14 tasks (1,036-D); classifiers SVM, Random Forest, XGBoost, LightGBM,
AdaBoost, Logistic Regression, MLP; six-fold subject-independent CV; accuracy, F1, AUC; for each
representation the best combinations **by test accuracy** are reported.

Not specified: individual feature definitions, preprocessing, hyperparameters, fold
stratification/seed, repetitions, F1 averaging, label variable and class counts.

## C2. Replication choices

- Cohort: merged JSON with all 14 task slots and non-missing `group` → **258 children,
  143 HD / 115 TD** (exactly the paper's count). No omission flags applied (the paper does not
  mention them).
- 74 features implemented from the category list (definitions in `scripts/r1_paper_features.py`).
- Classifiers with library defaults (scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0);
  standardization for SVM, LR and MLP.
- Six-fold stratified subject-level CV. "Paper-style" = one split (seed 0), best classifier by
  test accuracy. Because that selection is optimistic, we also report every classifier as the
  mean over 10 split seeds and a **nested** estimate in which the classifier is chosen by inner
  5-fold accuracy on the training children only.
- F1 reported as macro and weighted.

## C3. Minimaps under the same protocol

Same cohort, folds, classifiers and reporting. Representation: V3 minimaps (fixed physical scale,
8 px) of all nine encodings; frozen ImageNet encoders ResNet18 and the four encoders of the paper
(ResNet50, EfficientNet-B4, ViT-B/16, VGG16); per-task embeddings concatenated over 14 tasks.
Fusion as in the paper: feature concatenation with the kinematic vector. Paper-style best and
nested estimates are both reported, with the nested search spanning encoder × encoding ×
classifier.

## C4. Site control

All TD children were recorded at schools; 54 of 143 HD children at pedagogical-psychological
centres (`site_type_ppp`). Two checks for each representation: (a) predicting site among HD
children; (b) HD-vs-TD accuracy restricted to children recorded at schools (89 HD / 115 TD).

## C5. Screening outcome and confirmation (declared before fresh seeds were run)

Screening on split seeds 0–2 (stacked per-task logistic models; ≈80 minimap configurations) found
that minimaps with **task-level (cohort) colour ranges and an elapsed-time channel** close most of
the gap: ViT-B/16 on PAT_global (pressure, altitude, time) reached 80.2 % accuracy, equal to
stacked kinematic features (80.2 %). Because it is the maximum over many configurations, it is
re-evaluated on **fresh split seeds 10–19** together with these pre-declared arms:

1. `stack:vit_b_16 PAT_global` (screened winner);
2. `stack:` top-3 distinct minimap sets — vit_b_16 PAT_global, convnext_base PAT_hybrid,
   swin_b TTT_global;
3. arm 2 + kinematic vector at level 1 (paper-style fusion with kinematics);
4. `stack:kinematic74` (reference).

Reported: mean ± sd over the ten seeds, and the paper-style best single split.

---

# Addendum D — PAT_global transferred to PaHaW (fixed 2026-09-17, before any PaHaW model was fitted)

Data: `C:\Users\munif\Searches\datasets\PaHaW` (75 participants, 597 recordings, 8 tasks).
Nothing is selected on PaHaW: the representation, encoder and stacking recipe are fixed from
DiaGraMo (Addendum C), so PaHaW acts as an external test of that choice.

## D1. Reproduction of the paper's splits and reference pipelines

Outer 5 × 5 participant splits (`build_splits`, seed 20260907) and training-only tuning folds
(`build_selection_plan`, seed 20260908) are regenerated with the unchanged code. The four reference
pipelines of `competitive-task-subset-v1` (LPQ static, LPQ selected among 9 encodings, 83 kinematic
features + SVM, frozen ResNet18 + logistic) are recomputed from raw data with the unchanged
renderers, so that new arms can be compared pairwise on identical predictions. Agreement with the
published aggregates (T2/T3/T4 participant F1 0.614 / 0.645 / 0.628 / 0.602) is reported; small
numeric differences may arise from the Python 3.14 stack.

## D2. New representation (transferred unchanged)

PAT_global minimaps: fixed physical scale per task (px/unit = 472 / p99 contact extent of that
task), 8 px stroke, channels pressure / altitude / elapsed time with task-level p05–p95 ranges
computed on all 597 recordings without labels (PaHaW azimuth/altitude/time units are converted by
the same internal convention). Features: frozen ImageNet ViT-B/16 (768-D per recording).

## D3. Arms

Inside the paper's competitive protocol (per-task tuning on training-only folds, majority fusion,
task sets `literature_T234` = T2/T3/T4 (primary) and `all8`):
- `vit_PAT_global` — logistic head (as the paper's transfer arm);
- `resnet18_PAT_global` — logistic head (isolates the encoder);
- `lpq_PAT_global` — SVM (isolates the representation under the paper's own descriptor).

Stacking (the DiaGraMo recipe): per-task standardized logistic models → out-of-fold task
probabilities (inner 5-fold on outer-training participants; a missing task is imputed as 0.5) →
logistic meta-model; same 25 outer splits; for T2/T3/T4 and all8:
- `stack_vit_PAT_global` (**primary new arm**), `stack_kinematic83`, `stack_lpq_static`.

## D4. Endpoints and contrasts

Participant macro F1 (mean over 5 repeats), 95 % participant bootstrap intervals, paired
randomization. Primary family (T2/T3/T4, Holm over 4): `stack_vit_PAT_global` vs each of the four
published reference pipelines. Secondary: the same at all8; `vit_PAT_global` (majority fusion) vs
`resnet18_transfer`; `lpq_PAT_global` vs `lpq_selected`.

---

# Addendum E — reproduction of Diaz et al. (2019), "Dynamically enhanced static handwriting representation for Parkinson's disease detection" (fixed 2026-09-17)

Source: Pattern Recognition Letters 2019 / arXiv 2405.13438.

## E1. As specified in the paper

- Participants with all 8 tasks: 72 (36 PD, 36 HC).
- Images (432 × 288, grayscale): sample **points** plotted, not linked; on-surface black, in-air
  gray; x − min(x), y − mean(y). Variants: static (on-surface linked lines, their Table 1),
  velocity only (on-surface points), velocity + in-air (their proposal).
- Three representations per image: raw; 3 × 3 median-filter residual; horizontal+vertical edges.
- VGG16 ImageNet convolutional base to `block5_pool`, input 150 × 150 RGB (gray replicated):
  8,192 features per representation, 24,576 per task.
- Feature selection nested in CV: rank features by the accuracy of a single-feature linear SVM
  on the training fold, keep the top n.
- Classifiers: linear SVM (C = 1), RBF SVM (C = 1, γ = 1/n_features), RandomForest, ExtraTrees,
  AdaBoost (500 trees each).
- Stratified 10-fold CV, one pass. Per task and classifier, mean fold accuracy.
- Ensemble: per task, the classifier with the best accuracy; majority vote of the five tasks with the
  highest accuracy (selection made on the reported test accuracies). Reported: 86.67 % accuracy,
  AUC 83.33, sensitivity 89.17, specificity 80.83 (velocity + in-air); 81.25 % (velocity only);
  72.50 % (static).

## E2. Unspecified, our choices

- n (features kept) not given: grid n ∈ {10, 50, 100, 500, 1000}; all reported.
- Single-feature linear-SVM accuracy is computed as the training accuracy of the best threshold on
  that feature (a 1-D linear classifier), vectorized over features.
- Plotting: matplotlib scatter, round marker s = 3 pt² (≈ 2 px; size chosen to match their Fig. 2), independent axis autoscaling with default margins,
  drawn in time order (in-air gray 128, on-surface black), 100 dpi.
- Edge filter: Sobel horizontal and vertical, magnitude; residual = median(raw) − raw, rescaled
  to 0–255.
- VGG16: TorchVision `IMAGENET1K_V1` weights with ImageNet normalization (the paper used Keras
  weights with Caffe-style preprocessing). No feature standardization (not stated for images).
- Fold assignment: `StratifiedKFold(10, shuffle=True, random_state=s)`; paper-style = s = 0.

## E3. Reports

1. Paper-style: per task × classifier accuracy table and the best-5-task ensemble selected on
   those test accuracies (their procedure), for each n and image variant.
2. Robustness: the same over 10 fold seeds (mean ± sd).
3. Honest nested estimate: classifier per task and the five tasks chosen by inner 5-fold CV on the
   training participants only; majority vote on the outer test fold.

---

# Addendum F — reproduction of Casademunt (2023) (fixed 2026-09-17)

Thesis code `vibrantsalt/TFG` at commit `c721578` (the audited commit), `pahaw_loader.py` and `nn.py`
unchanged, run from `runs/casademunt` (AGPL-3.0, not redistributed here).

- Split (notebook configuration 1): healthy and PD ID lists shuffled separately with
  `random.Random(17)`; test = first 7 H + first 6 PD (H 32, 41, 61, 72, 84, 85, 91; PD 2, 6, 7, 18,
  24, 53), 62 training participants.
- Per task (T2, T3, T4): five letter sets per task; one 111 × 111 grayscale crop centred on every
  on-surface coordinate (jump 1); LeNet-style CNN (2 conv + 3 FC), CrossEntropy, Adam 1e-3,
  batch 10, 30 epochs, `torch.manual_seed(47)`; crop predictions → coordinate vote → length-weighted
  letter-set and task decisions. Published: accuracy 69.23 / 61.54 / 69.23 %, PD-class F1
  66.67 / 61.54 / 66.67 %.
- Engineering deviations: parallel crop rendering, in-memory crop cache, GPU training, seed also set
  before model initialization, ties in the coordinate vote seeded.
- Robustness: 10 further stratified 62/13 splits (`random.Random(s)`, s = 1…10), same recipe; also a
  participant majority vote over T2/T3/T4.

---

# Addendum G — head-to-head comparison under each protocol (fixed 2026-09-17)

Cohort for every arm: the 72 PaHaW participants with all eight tasks (36 PD / 36 HC), i.e. the
cohort Diaz et al. use. Representations, each a per-task feature matrix:

| Key | Representation |
|---|---|
| `lpq_static` | static trace, LPQ 768 (VISAPP paper baseline) |
| `lpq_SAZ` | minimap SAZ, LPQ 768 (the paper's representation) |
| `lpq_PAT_global` | PAT_global minimap, LPQ 768 |
| `vit_PAT_global` | PAT_global minimap, frozen ViT-B/16 768 |
| `resnet18_SAZ` | SAZ minimap, frozen ResNet18 512 (the paper's transfer arm) |
| `kinematic83` | 83 kinematic/pressure attributes (Drotár-style, our specification) |
| `diaz_velocity_inair` | Diaz points + in-air image, VGG16 24,576 |
| `diaz_static` | Diaz static-lines image, VGG16 24,576 |

Protocols:
- **A (ours)**: 5 repeats × 5 participant-stratified folds, per-task hyperparameters chosen on
  three training-only folds, majority vote over the task set (T2–T4 primary, all 8 secondary);
  SVM for LPQ/kinematic, L2 logistic for CNN features, as in the paper.
- **B (Diaz)**: stratified 10-fold CV, nested top-n feature selection (kinematic attributes standardized inside each training fold, as Diaz do for their dynamic features), five classifiers, best
  classifier per task and best five tasks; reported paper-style (selection on test accuracies) and
  nested (selection inside training). Five fold seeds.
- **C (Casademunt)**: single 62/13 split (thesis seed 17) plus the ten extra splits of Addendum F;
  per-task model tuned on the 62 training participants; accuracy on the 13 test participants for
  T2, T3, T4 and their majority vote.

No representation or classifier is chosen using PaHaW test results in protocol A or in the nested
variants of B and C.
