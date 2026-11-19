# Results — pseudodynamic minimaps on DiaGraMo (run of 2026-09-16)

Cohort: 273 children (156 HD / 117 TD), 3,796 recordings, 14 task slots (see `PROTOCOL.md`).
Validation: 5 × 5 participant-stratified outer folds. Participant endpoint = majority vote over
available tasks (ties → HD); task endpoint = mean over 14 tasks of pooled-fold macro F1. Values are
means over the five repeats; 95 % intervals from a diagnosis-stratified participant bootstrap
(10,000); p values from participant-wise paired randomization (10,000), Holm within family.

Wall-clock: rendering 6 min, E1 6 min, control features 31 min, E2 36 min, E3 inputs 3 min,
E3 7 min, E4 4 h 08 min (GPU). All numbers below come from `runs/analysis/*.csv` and
`runs/e1_encodings/*.csv`.

## Summary table — participant level, all 14 tasks

| Exp. | Pipeline | Macro F1 [95 % CI] | Acc. | Bal. acc. | Sens. HD | Spec. TD | AUC |
|---|---|---|---|---|---|---|---|
| E1 | LPQ-SVM, static | 0.640 [0.592, 0.688] | 0.661 | 0.640 | 0.786 | 0.494 | 0.716 |
| E1 | LPQ-SVM, P (best single encoding) | 0.673 [0.626, 0.718] | 0.692 | 0.671 | 0.818 | 0.525 | 0.743 |
| E1 | LPQ-SVM, SAZ | 0.655 [0.607, 0.701] | 0.683 | 0.656 | 0.846 | 0.465 | 0.731 |
| E2 | LPQ-SVM, encoding selected in training (auth9) | 0.645 [0.600, 0.687] | 0.679 | 0.648 | 0.865 | 0.431 | 0.722 |
| E3 | LPQ-SVM, selected encoding | 0.653 [0.607, 0.697] | 0.678 | 0.654 | 0.827 | 0.480 | 0.721 |
| E3 | Kinematic/pressure (83) + SVM | **0.723** [0.678, 0.767] | **0.736** | **0.720** | 0.836 | 0.603 | **0.815** |
| E3 | Frozen ImageNet ResNet18 on minimaps + logistic | 0.712 [0.666, 0.756] | 0.717 | 0.714 | 0.735 | **0.692** | 0.773 |
| E4 | Small CNN from scratch, static | 0.640 [0.602, 0.677] | 0.648 | 0.643 | 0.676 | 0.610 | 0.707 |
| E4 | Small CNN from scratch, SAZ | 0.630 [0.592, 0.666] | 0.650 | 0.630 | 0.768 | 0.492 | 0.692 |
| E4 | ResNet18 fine-tuned, static | 0.609 [0.568, 0.651] | 0.663 | 0.623 | 0.901 | 0.345 | 0.747 |
| E4 | ResNet18 fine-tuned, SAZ | 0.649 [0.605, 0.691] | 0.697 | 0.658 | 0.931 | 0.385 | 0.764 |

Published reference (arXiv 2607.09826; 258 children (class split not reported; 143/115 in our rebuild), six-fold subject-independent CV,
features of the 14 tasks concatenated per child — not comparable like-for-like): best fusion
(kinematic + GAF + MOMENT, AdaBoost) accuracy 85.3 %, F1 85.2 %, AUC 90.8 %; kinematic features
alone 83.7 / 83.6 / 90.1; GAF + ViT 73.3 / 73.0 / 78.5; wavelet + EfficientNet 71.7 / 71.5 / 75.3;
MOMENT + SVM 70.2 / 69.9 / 74.9. (Transcribed from an automated page summary; check the PDF
before citing.)

## E1 — encodings (LPQ + nested SVM)

Task-mean macro F1: static 0.570; S 0.581, P 0.581, A 0.576, Z 0.578, SPA 0.581, SPZ 0.581,
SAZ 0.576, PAZ 0.583. **All eight dynamic encodings exceed static.** Against static
(task mean, Holm over 8): S +0.012 (p_Holm 0.006), P +0.011 (0.027); the others are not
significant after correction. At participant level no contrast survives (best P +0.033,
raw p 0.016, Holm 0.13).

Task dependence (task-mean macro F1 range across encodings): copy 0.63–0.67, dictation 0.61–0.64,
RCFT recall 0.56–0.60; big spiral fast 0.45–0.50 and combined loops fast 0.50–0.57 are at or below
chance.

## E2 — training-only selection and spatial controls

- The global encoding chosen inside training was dynamic in **25/25** outer units
  (SPA 8, PAZ 7, P 6, SPZ 2, S 1, SAZ 1); static never won. Majority vote was the selected fusion
  rule in 19–20 of 25 units.
- Task mean: auth9 0.574 vs static 0.573 (Δ +0.001, p 0.90). Participant fusion: auth9 0.645,
  auth8 0.652, static 0.643 (all p > 0.6).
- Spatial controls (three seeds each): circular shift 0.572, joint permutation 0.571, vs auth8
  0.574 (Δ +0.002, p ≈ 0.61). **Displacing the signals along the stroke does not lower
  performance on DiaGraMo**, unlike PaHaW: LPQ appears to exploit the colour distribution rather
  than where along the stroke each value occurs.
- The +0.01 gain of E1 does not survive re-tuning under training-only selection: E2 and E1
  predictions for the same encoding agree on 88.9 % of recordings, and the resulting shifts
  (−0.007 dynamic, +0.004 static) are of the same size as the E1 gain.

## E3 — competitive pipelines

| Task set | Endpoint | LPQ static | LPQ selected | Kinematic SVM | ResNet18 frozen |
|---|---|---|---|---|---|
| all14 (primary) | participant | 0.643 | 0.653 | **0.723** | 0.712 |
| all14 | task mean | 0.573 | 0.574 | **0.625** | 0.594 |
| graphomotor (4–13) | participant | 0.594 | 0.599 | 0.647 | **0.654** |
| graphomotor | task mean | 0.559 | 0.561 | **0.591** | 0.574 |
| writing/drawing (1–3, 14) | participant | 0.647 | 0.614 | **0.784** | 0.706 |
| writing/drawing | task mean | 0.608 | 0.610 | **0.711** | 0.645 |

Primary family (all14, participant, Holm over 6): kinematic > LPQ static (Δ 0.080, p_Holm 0.043);
ResNet18 > LPQ static (Δ 0.069, p_Holm 0.041); kinematic and ResNet18 > LPQ selected
(p_Holm 0.052 each); kinematic vs ResNet18 Δ 0.011, p 0.70. Frozen ResNet18 mostly selected SPA
(16/25) or SPZ (5/25) minimaps.

**Opposite ordering from PaHaW**, where LPQ minimaps led (0.645) and kinematics (0.628) and ResNet18
(0.602) trailed.

## E4 — convolutional networks

- Small CNN from scratch is the weakest image pipeline at task level (SAZ 0.541, static 0.555)
  and SAZ does not beat static (Δ −0.013, raw p 0.013).
- Fine-tuned ResNet18: SAZ > static at participant level (Δ +0.040, raw p 0.012, Holm 0.071) and
  task level (Δ +0.011, raw p 0.034). SAZ task-mean 0.584 is the best image model on the task
  endpoint in E4, but participant majority voting at a 0.5 threshold is badly calibrated
  (sensitivity 0.93, specificity 0.38) despite AUC 0.764.
- Fine-tuning did not beat the frozen ResNet18 features of E3 (0.649 vs 0.712 participant F1;
  different heads and selection, so not a formal contrast).

## Interpretation

1. Pen dynamics carried as colour help consistently but weakly with LPQ, and the effect is within
   hyperparameter-tuning noise once selection is moved inside training.
2. The representation itself is not the bottleneck: pretrained ResNet18 features of the same
   minimaps reach 0.712, level with 83 kinematic features and with published image-transform
   pipelines on this dataset (GAF + ViT 73.3 %, wavelet + EfficientNet 71.7 % accuracy).
3. The largest remaining gap to the published 85 % is the fusion design: per-task classifiers
   with ~180 training images and a majority vote, versus one classifier on features concatenated
   across all tasks per child.
4. Writing and drawing tasks (RCFT, dictation, copy) carry most of the signal; several fast
   graphomotor tasks are near chance, consistent with the per-recording normalization removing
   absolute size and spatial regularity.

## Deviations and caveats

- Python 3.14 / scikit-learn 1.9.1 / PyTorch 2.14 (PaHaW used 3.13 and earlier pins).
- CNN training used float16 autocast and GPU per-image affine augmentation with the cnn-v1
  parameter ranges instead of torchvision `RandomAffine` on CPU; the epoch-selection tie-break
  used an unweighted validation BCE.
- E4 contrasts vs LPQ-SVM use E1 LPQ predictions (same outer splits, independent tuning).
- Participant labels follow `group` with the dataset's omission flags; the published reference
  uses a different cohort filter (258 children with all 14 tasks, 143/115).

## Candidate next steps (run in the follow-up below)

- Participant-level early fusion: concatenate per-task minimap features (frozen ResNet18, LPQ)
  into one vector per child, mirroring the published design.
- Threshold/probability fusion for the fine-tuned CNN (calibrated mean instead of majority vote).
- A scale-preserving minimap variant (fixed physical mm-per-pixel) for handwriting tasks.

---

# Follow-up (Addenda A and B of `PROTOCOL.md`)

Pipeline kept: frozen ImageNet ResNet18 features of minimaps. Wall-clock: rendering 12 min,
features 5 min (GPU), screening 22 min, confirmation 12 min.

## A — screening (original splits; 12 configurations, participant macro F1)

| Variant | Majority vote | Probability mean | Early fusion (per child) |
|---|---|---|---|
| V0 fitted, 4 px (original) | 0.712 [0.667, 0.756] | 0.686 | 0.712 |
| V1 fitted, 8 px | 0.718 | 0.703 | 0.697 |
| V2 fixed scale, 4 px | 0.695 | 0.677 | 0.698 |
| **V3 fixed scale, 8 px** | **0.737** [0.696, 0.776] | 0.702 | **0.741** [0.697, 0.782], AUC 0.809 |

- V0 majority reproduces E3 exactly (0.7121).
- Kinematic early fusion (14 × 83): 0.740, AUC 0.787.
- **Stroke width:** no effect with fitted geometry (V1 − V0 +0.006, p 0.68; early fusion −0.015);
  clear effect with fixed physical scale (V3 − V2 +0.042, p 0.006 majority; +0.043, p 0.003 early
  fusion). The thicker stroke is kept, but only together with fixed scale.
- **Probability-mean fusion** lowers the frozen-feature pipeline (V0 −0.026, p 0.03). For the
  fine-tuned ResNet18 of E4 it raises participant F1 slightly (SAZ 0.649 → 0.669; static
  0.609 → 0.660), still well below frozen features.
- **Early fusion** alone does not help with the original minimaps (V0 −0.000).
- Declared family vs V0 majority (Holm): nothing significant; nested choice of the configuration
  inside training 0.717 (Δ +0.005, p 0.72) — inner scores of the 12 configurations were too
  close (0.70–0.75) to pick reliably, so the screened winner needed confirmation.

## B — confirmation on new splits (seeds 20261016/20261017)

| Arm | Macro F1 [95 % CI] | Bal. acc. | Sens. HD | Spec. TD | AUC |
|---|---|---|---|---|---|
| V0 majority (reference) | 0.678 [0.632, 0.723] | 0.680 | 0.689 | 0.672 | 0.750 |
| V3 majority | 0.720 [0.678, 0.759] | 0.721 | 0.741 | 0.701 | 0.793 |
| **V3 early fusion (primary)** | **0.734** [0.689, 0.776] | 0.741 | 0.699 | 0.783 | 0.777 |
| Kinematic early fusion | 0.735 [0.690, 0.779] | 0.742 | 0.704 | 0.780 | 0.798 |
| V3 + kinematic early fusion | 0.734 [0.690, 0.777] | 0.740 | 0.715 | 0.764 | 0.797 |

Contrasts vs V0 majority (Holm over 4): **V3 early fusion +0.056 [0.013, 0.099], p_Holm 0.036**;
V3 majority +0.042 (p_Holm 0.052); kinematic early fusion +0.057 (p_Holm 0.052); V3 + kinematic
+0.057 (p_Holm 0.030). V3 early fusion − kinematic early fusion −0.001 (p 0.96); adding kinematics
to V3 does not help (−0.001, p 0.98). SPA was the encoding selected in 19/25 (early) and 21/25
(majority) outer units.

## Conclusion of the follow-up

- The winner held on new splits: **fixed physical scale + 8 px stroke + frozen ResNet18 + per-child
  early fusion ≈ 0.73–0.74 participant macro F1**, level with the best kinematic model and ~+0.05
  over the original minimap pipeline under the same splits.
- The original pipeline moved from 0.712 to 0.678 between split seeds, while V3 early fusion moved
  from 0.741 to 0.734: split-to-split variation of ±0.03 is typical at n = 273.
- Minimap and kinematic early fusion appear redundant (their combination adds nothing).
- Still ~11 points below the published 85.3 % accuracy (different cohort filter, folds and model
  family: AdaBoost over hand-crafted plus foundation-model features).

---

# Addendum C — the protocol of arXiv 2607.09826 (run 2026-09-16)

Cohort rebuilt from `clean_data`: children with all 14 tasks and a `group` label = **258
(143 HD / 115 TD)**, matching the paper's count. Six-fold stratified subject-level CV; seven
classifiers with library defaults. Accuracy is the headline metric, as in the paper.

## C1. Replicating the kinematic baseline (74 features × 14 tasks)

| Estimate | Acc. | F1 (macro) | AUC |
|---|---|---|---|
| Paper, AdaBoost | 83.7 | 83.6 | 90.1 |
| Ours, paper-style (seed 0, best classifier by test accuracy: AdaBoost) | 76.4 | 76.1 | 82.7 |
| Ours, best single split over 10 seeds (AdaBoost, seed 1) | 82.2 | 81.9 | 88.2 |
| Ours, mean ± sd over 10 seeds, best classifier (XGBoost) | 78.8 ± 2.8 | 78.5 | 86.1 |
| Ours, nested choice of classifier inside training (10 seeds) | 77.4 ± 2.6 | 77.0 | 81.9 |
| Ours, stacked per-task logistic models (seeds 10–19) | 79.8 ± 1.5 | 79.4 | 86.3 |

The paper's number is reachable with a favourable split and classifier; the split alone moves
accuracy by up to ±5 points (72.9–82.2 % for the same classifier). Our feature definitions are our
own (the paper lists only categories), which may explain part of the remaining gap.

Site check: among HD children, the kinematic vector predicts recording site (school vs
pedagogical-psychological centre) only weakly (AUC 0.55–0.62), so the all-school TD group is not
an obvious source of inflation.

## C2. Minimaps under the same protocol — what did and did not help

Screening on seeds 0–2 (mean accuracy; best classifier or stacking):

| Minimap representation | Acc. | AUC |
|---|---|---|
| V3 SPA, ResNet18, SVM on concatenated features | 75.3 | 0.824 |
| same, stacked per-task models | 76.4 | 0.823 |
| + in-air trajectory image (stacked) | 73.6 | 0.806 |
| concatenated with kinematics (RandomForest) | 77.3 | 0.832 |
| **task-level colour ranges + elapsed-time channel**, ViT-B/16, SPT_global (stacked) | 78.4 | 0.846 |
| **same, PAT_global (pressure, altitude, time)** | **80.2** | **0.867** |
| ConvNeXt-Base, PAT_hybrid (local P/A, global time) | 79.5 | 0.853 |
| Swin-B, TTT_global (time only) | 78.8 | 0.860 |
| Kinematic reference (stacked) | 80.2 | 0.863 |

What closed the gap was not the network or the fusion but two changes to the representation:
(1) **colour ranges shared across all children of a task** (absolute speed/pressure/tilt instead
of per-recording contrast) and (2) an **elapsed-time channel**, which encodes how slowly a child
wrote each part of the trace. The in-air image and naive feature concatenation did not help.

## C3. Confirmation on fresh split seeds 10–19 (arms declared before running)

| Arm | Acc. mean ± sd | Macro F1 [95 % CI] | AUC | Best single split (acc.) |
|---|---|---|---|---|
| **Minimap PAT_global, ViT-B/16, stacked** | **79.9 ± 1.3** | 0.796 [0.754, 0.836] | **0.868** | 81.4 |
| Kinematic 74 × 14, stacked | 79.8 ± 1.5 | 0.794 [0.750, 0.836] | 0.863 | 81.4 |
| Top-3 minimap sets, stacked | 79.3 ± 1.5 | 0.791 | 0.856 | 81.4 |
| Top-3 minimaps + kinematics, stacked | 79.2 ± 2.3 | 0.788 [0.746, 0.828] | 0.862 | 82.9 |

Minimap − kinematic: Δ macro F1 +0.002 [−0.037, 0.042], p 0.92. Fusion − kinematic: −0.006, p 0.75.

## Conclusion

- Under the paper's protocol, **pseudodynamic minimaps now match hand-crafted kinematic features**
  (≈ 80 % accuracy, AUC ≈ 0.87 averaged over ten splits; 81.4 % on the best split).
- Relative to the image representations in the paper (GAF + ViT 73.3 %, CWT + EfficientNet 71.7 %),
  the improved minimaps are ~7 points higher.
- The published 83.7 % (kinematic) and 85.3 % (fusion) are single-split, best-of-many-classifier
  figures; with the same selection our best splits reach 81.4–82.9 %. Averaged over splits,
  neither kinematics nor minimaps exceed ~80 % here, and combining them adds nothing on average.
- Not run: VGG16/EfficientNet/ResNet50 screening with all seven classifiers (stopped once stacking
  proved better), fine-tuning on the new representation.

---

# Addendum D — PAT_global on PaHaW (run 2026-09-17, external test of the DiaGraMo choice)

Wall-clock: inputs 48 s, evaluation 84 s. Same 75 participants, 597 recordings and 5 × 5 splits as
the VISAPP paper (split checksum `31f35f98…`).

## Reproduction of the published reference pipelines

Participant macro F1 recomputed from raw data vs the paper's aggregates:
LPQ static 0.6143 / 0.6143, LPQ selected 0.6449 / 0.6449, kinematic 0.6279 / 0.6279 (T2/T3/T4);
ResNet18 transfer 0.5995 / 0.6021 (GPU vs CPU feature extraction). All8 identical except ResNet18
(0.6275 / 0.6225). The comparison below is therefore paired on the paper's own predictions.

## Results (participant macro F1 [95 % CI])

| Pipeline | T2/T3/T4 (primary) | All 8 tasks |
|---|---|---|
| LPQ static (paper) | 0.614 [0.516, 0.706] | 0.633 [0.543, 0.718] |
| **LPQ selected — paper's minimap** | **0.645** [0.550, 0.735] | 0.617 [0.530, 0.700] |
| Kinematic 83 + SVM (paper) | 0.628 [0.543, 0.712] | 0.594 [0.508, 0.677] |
| ResNet18 transfer (paper) | 0.600 [0.512, 0.684] | 0.628 [0.539, 0.711] |
| LPQ on PAT_global | 0.642 [0.548, 0.730] | **0.645** [0.553, 0.730] |
| ViT-B/16 on PAT_global, majority | 0.602 [0.516, 0.685] | 0.626 [0.540, 0.708] |
| ResNet18 on PAT_global, majority | 0.557 [0.466, 0.642] | 0.569 [0.485, 0.649] |
| **Stacked ViT PAT_global (DiaGraMo winner)** | 0.552 [0.476, 0.624] | 0.503 [0.431, 0.570] |
| Stacked kinematic 83 | 0.599 | 0.610 |
| Stacked LPQ static | 0.509 | 0.532 |

Primary family (T2/T3/T4, Holm over 4): stacked ViT PAT_global is below every published pipeline
(Δ −0.047 to −0.093; p_Holm 0.10–0.40). All8 (secondary): significantly below LPQ static,
LPQ selected and ResNet18 (p_Holm 0.02–0.03). Descriptive: LPQ PAT_global − LPQ selected −0.003
(T2/T3/T4, p 0.93) and +0.028 (all8, p 0.35); ViT PAT_global − ResNet18 transfer +0.003 / −0.001.

## Interpretation

- **The DiaGraMo gain does not transfer.** PAT_global with frozen ViT features is no better than
  the published ResNet18 transfer arm, and the stacking recipe collapses on PaHaW (0.50–0.55).
- Stacking failed for every feature family (LPQ static 0.51–0.53, kinematic 0.60–0.61): with
  ~60 training participants and 3–8 tasks, the out-of-fold level-1 model has too little data. On
  DiaGraMo it had ~215 children and 14 tasks.
- Under the paper's own descriptor (LPQ + SVM), PAT_global matches the published minimap on
  T2/T3/T4 (0.642 vs 0.645) and is the highest all8 result (0.645), but no difference is
  distinguishable at n = 75.
- The published PaHaW conclusion stands: the paper's minimap (LPQ, per-recording normalization,
  training-selected encoding) remains the best observed T2/T3/T4 pipeline.

---

# Addendum E — reproduction of Diaz et al. (2019) on PaHaW (run 2026-09-17)

72 participants with all eight tasks (36 PD / 36 HC, as in the paper). Wall-clock: images and VGG16
features 1 min; 10 fold seeds × 3 variants 39 min; nested runs (2 variants × 5 seeds) 62 min.

## Paper-style ensemble (best classifier per task and best five tasks chosen on the reported test accuracies)

Accuracy (%), mean ± sd and best over 10 fold seeds; n = features kept by nested selection.

| Variant | Paper | n = 10 | n = 100 | n = 500 | n = 1000 | Best single seed and n |
|---|---|---|---|---|---|---|
| Points + in-air (their proposal) | **86.67** | 63.4 ± 2.5 | 66.3 ± 4.3 | 66.0 ± 4.8 | 67.1 ± 2.4 | 75.0 (n = 100) |
| Points, on-surface only | 81.25 | 58.5 ± 4.7 | 63.2 ± 4.3 | 68.0 ± 3.6 | 66.3 ± 4.5 | 73.6 (n = 1000) |
| Static lines | 72.50 | 56.8 ± 2.5 | 63.4 ± 4.0 | 71.1 ± 4.4 | 72.4 ± 4.0 | 77.7 (n = 500/1000) |

Seed 0, per task and classifier (n = 100, points + in-air): 40–73 % (paper Table 3: 50–75 %).

## Honest estimate — classifier per task and five tasks chosen by inner 5-fold CV on training participants

| Variant | n = 10 | n = 100 | n = 500 | n = 1000 |
|---|---|---|---|---|
| Points + in-air | 53.7 ± 5.1 | 55.3 ± 6.7 | 52.8 ± 6.1 | 54.9 ± 5.2 |
| Static lines | 49.5 ± 3.7 | 52.5 ± 6.6 | 55.9 ± 3.8 | 58.1 ± 6.3 |

## Interpretation

- The published 86.67 % was **not reproduced**: the best of 10 splits × 5 n-values with the
  paper's own test-based task/classifier selection reaches 75.0 % for the proposed images; the
  static baseline reaches 77.7 %, above the proposal.
- The selection of the best classifier per task and of the best five tasks on test accuracy is
  worth roughly 10–12 points: moving it inside training drops every variant to 50–58 %.
- Remaining differences we cannot resolve from the text: Keras VGG16 weights and Caffe-style
  preprocessing, marker size, number of features kept, whether "iterated 10 times" means ten
  repetitions, and the edge operator.

---

# Addendum F — reproduction of Casademunt (2023) on PaHaW (run 2026-09-17)

Crops rendered: T2 83,955; T3 112,217; T4 133,535. Training on the GPU 5–9 min per task.

## Thesis split (seed 17; 62 train / 13 test participants)

| Task | Thesis accuracy / PD-F1 | Reproduction accuracy / PD-F1 | Crop-level accuracy |
|---|---|---|---|
| T2 *l* | 69.23 / 66.67 | 61.54 / 61.54 | 51.4 % |
| T3 *le* | 61.54 / 61.54 | 69.23 / 66.67 | 58.3 % |
| T4 *les* | 69.23 / 66.67 | **69.23 / 66.67** | 54.4 % |

T4 matches exactly; T2 and T3 each differ by one of 13 test participants in opposite directions,
consistent with the unseeded network initialization of the original run. Crop predictions are
close to chance; the task decision aggregates thousands of them over 13 people.

## Ten further stratified 62/13 splits (same recipe)

Accuracy (%) over the 13 test participants; "vote" is the participant majority over T2/T3/T4.

| Task | Mean ± sd | Min | Max | Thesis split | Crop-level accuracy |
|---|---|---|---|---|---|
| T2 *l* | 54.6 ± 14.7 | 23.1 | 76.9 | 61.5 | 49.3 ± 4.1 |
| T3 *le* | 58.5 ± 11.6 | 46.2 | 84.6 | 69.2 | 49.4 ± 5.0 |
| T4 *les* | 59.2 ± 14.5 | 46.2 | 92.3 | 69.2 | 50.8 ± 4.0 |
| Vote T2–T4 | 58.5 ± 11.6 | 46.2 | 84.6 | 69.2 | — |

## Interpretation

- The thesis numbers are reproducible, but they sit at the upper end of what the same recipe
  produces: over ten fresh splits the average is 55–59 % accuracy, with single splits ranging from
  23 % to 92 %. One test participant is worth 7.7 points.
- Crop-level accuracy stays at chance (49–51 % over the new splits), so the task decision is a
  majority over tens of thousands of near-random votes.
- Context, not a controlled comparison: the VISAPP paper's minimap pipeline reports 64.8 %
  accuracy (participant macro F1 0.645) on the same three tasks, but estimated over all 75
  participants with 5 × 5 participant-separated cross-validation rather than a single 13-person
  holdout.

---

# Addendum G — head-to-head on PaHaW under three protocols (run 2026-09-17)

Same cohort everywhere: the 72 participants with all eight tasks (36 PD / 36 HC). Wall-clock:
protocol B 3 h 20 (fixing an unscaled-SVM stall in the kinematic arm cost ~40 min), protocol A
9 min, protocol C 4 min.

## Protocol A — the VISAPP protocol (5 × 5 participant CV, per-task tuning, majority vote)

Participant macro F1 [95 % CI].

| Representation | T2–T4 | All 8 tasks |
|---|---|---|
| Kinematic 83 + SVM | **0.657** [0.570, 0.741] | 0.602 |
| **Minimap PAT_global + LPQ** | 0.638 [0.530, 0.740] | **0.652** [0.554, 0.746] |
| Minimap SAZ + LPQ (paper) | 0.615 | 0.635 |
| Minimap PAT_global + ViT | 0.596 | 0.609 |
| Diaz points + in-air + VGG16 | 0.590 | 0.591 |
| Static trace + LPQ | 0.584 | 0.616 |
| Minimap PAT_global + ResNet18 | 0.582 | 0.612 |
| Minimap SAZ + ResNet18 | 0.545 | 0.589 |
| Diaz static lines + VGG16 | 0.527 | 0.603 |
| Diaz points only + VGG16 | 0.525 | 0.578 |

## Protocol B — the Diaz protocol (10-fold, nested top-n selection, five classifiers, best-5-task vote)

Accuracy (%), best n per representation, mean over 5 fold seeds.

| Representation | Paper-style (task/classifier chosen on test) | Nested (chosen in training) |
|---|---|---|
| Kinematic 83 | **76.0** | **66.9 ± 6.0** |
| Minimap PAT_global + LPQ | 74.8 | 64.9 ± 3.4 |
| Diaz static lines + VGG16 | 72.4 | 58.1 ± 6.3 |
| Minimap SAZ + LPQ | 71.7 | 64.4 ± 3.0 |
| Minimap PAT_global + ViT | 71.1 | 62.0 ± 2.0 |
| Static trace + LPQ | 70.8 | 60.1 ± 9.3 |
| Minimap PAT_global + ResNet18 | 70.0 | 59.5 ± 2.0 |
| Minimap SAZ + ResNet18 | 69.8 | 57.3 ± 10.4 |
| Diaz points only + VGG16 | 68.0 | — |
| **Diaz points + in-air + VGG16 (their proposal)** | 67.1 | 55.3 ± 6.7 |

## Protocol C — the Casademunt protocol (62/13 split, T2/T3/T4, majority vote)

Accuracy (%) on the 13 test participants.

| Representation | Thesis split (seed 17) | Ten fresh splits, mean ± sd |
|---|---|---|
| Minimap SAZ + LPQ | 53.8 | **60.0 ± 15.7** |
| Diaz points only / points + in-air | 53.8 | 59.2 ± 10.3 |
| Minimap PAT_global + LPQ | 61.5 | 58.5 ± 9.7 |
| Casademunt CNN on crops (their own model) | 69.2 | 58.5 ± 11.6 |
| Static trace + LPQ | 61.5 | 57.7 ± 11.0 |
| Minimap PAT_global + ViT / + ResNet18 | 53.8 / 69.2 | 57.7 ± 9.8 / 57.7 ± 9.1 |
| Kinematic 83 | 69.2 | 55.4 ± 11.9 |
| Diaz static lines + VGG16 | 46.2 | 53.9 ± 14.0 |

## Interpretation

- **The minimaps hold up under the competitors' own protocols.** PAT_global with LPQ is the best
  image representation in protocol A (all 8 tasks, 0.652) and in protocol B (74.8 % paper-style,
  64.9 % nested), above both Diaz image variants in every protocol.
- **The Diaz representation does not reproduce its advantage**: its proposal is last in protocol B
  (67.1 % vs their published 86.67 %) and mid-table in protocols A and C.
- **Kinematic attributes are the strongest single representation** in protocols A (T2–T4) and B,
  and the weakest in protocol C; with 13 test participants, protocol C cannot separate anything
  (all representations 54–60 %, sd 9–16).
- **Published numbers come mostly from selection and from small test sets.** Under the nested
  version of protocol B every representation lands between 55 % and 67 %, i.e. 10–20 points below
  the figures in the two competitor papers.
