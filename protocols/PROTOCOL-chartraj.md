# Protocol — UCI Character Trajectories

Fixed on 19 November 2026, **before any classifier was fitted on this cohort**. Decided from the
dataset documentation, the reconstructed signals and rendered images only.

Common decisions — rendering parameters, descriptor, nested design, bootstrap, randomisation,
spatial controls, capture floor — are in [`PROTOCOL-common.md`](PROTOCOL-common.md).

## 0. Why this cohort exists in the study

Every clinical cohort here shares a property that is easy to miss: the task fixes the shape. A
participant is told to trace a spiral, so what varies between a patient and a control is *how*
the pen moved, not *what* was drawn. The minimap encodes exactly that, which is the study's
explanation for where it gains and where it does not.

Character Trajectories is the control for that explanation. The label **is** the shape: a reader
identifies a character from ink alone. If the explanation is right, the static trace is already
close to sufficient here and the minimap should add little — the opposite of the Parkinson
drawing cohorts, with the same pipeline, the same descriptor and the same validation design.

It is also the only cohort in the study with no clinical content whatsoever, which matters for a
claim stated about encoding rather than about disease.

## 1. Cohort, unit and labels

- Source: UCI Machine Learning Repository, *Character Trajectories* (Williams, B. H.,
  DOI 10.24432/C58G7V), `mixoutALL_shifted.mat`: 2,858 samples, 20 characters, **one writer**,
  Wacom tablet at 200 Hz, three released channels.
- **The observational unit is the recording**, because there is only one writer. Participant
  fusion is therefore the identity and the participant-stratified splitter reduces to
  stratification over recordings. This is a structural difference from every other cohort and is
  reported as such; no participant-level claim is made here.
- Three character pairs are declared, chosen for shape similarity by inspecting the character
  list, **before any model was fitted**. Each pair is one task slot, and the positive class is the
  second character:

| slot | pair | negative `A` | positive `B` | recordings |
|---|---|---|---|---|
| 1 | `u` vs `v` | 131 | 155 | 286 |
| 2 | `o` vs `a` | 141 | 171 | 312 |
| 3 | `m` vs `n` | 125 | 130 | 255 |

  853 recordings in all. The remaining 14 characters are not used; the pairs were fixed in
  advance and are not revisited after seeing a metric.

## 2. What the released data is, and what is undone

The archive does not ship trajectories. It ships rows that the authors produced by numerically
differentiating the captured trajectory, smoothing it with a Gaussian of sigma 2, and dividing by
`consts.datanorm`. `scripts/x1_chartraj_extract.py` undoes the normalisation and integrates, and
writes one plain-text recording per sample. Consequences, all accepted rather than corrected:

- **The trace is a reconstruction and the speed channel is the stored quantity.** This is the
  inverse of every other cohort, where position is measured and speed is derived. It is the main
  reason this cohort is reported as a directional control and not as a headline result.
- **The smoothing is the authors', not ours.** Sigma 2 at 200 Hz removes high-frequency pen
  dynamics. If anything, this works *against* a minimap gain, so a null result here is weaker
  evidence than a gain would have been. Stated now rather than after the fact.
- **The samples were shifted so their velocity profiles best match the set mean.** That is a
  temporal alignment applied before release, and it is a further reason not to read this cohort
  as a measurement of raw dynamics.
- **Pen-tip force is plateau-dominated**: it rises, holds, and falls at pen lift, so the P
  channel saturates over most of the trace. Its spread in the rendered images is narrower than in
  any other cohort.
- **Timestamps are reconstructed as exact 5 ms steps** from the documented 200 Hz, so this cohort
  has no sampling-rate variation and no clock origin. Its capture floor is therefore chance **by
  construction**, which makes it the one cohort where a floor measurement is a check on the floor
  procedure itself rather than a finding about the data.

## 3. Signal conversion and contact

Materialised columns are `x, y, time_ms, state, pressure`, converted on load to the internal order
`y, x, timestamp, state, azimuth, altitude, pressure`. `y` is negated, as in the other tablet
cohorts, so characters are not rendered upside down; verified by eye
(`runs/visual_check/chartraj_contact.png`). Azimuth and altitude slots are zero-filled and no
encoding that reads them is declared.

**Contact is positive derived force.** The authors state they segmented characters by a force
cut-off and kept only single pen-down segments, but the released samples carry a lead-out in which
the integrated force sits at its minimum. Treating that as contact draws a stroke the pen did not
make. This is a declared rule, not a tuned threshold, and it is the same rule the authors describe.

## 4. Encodings

Static, **S** and **P**. There is no azimuth and no altitude in the source, so no triple encoding
is defined for this cohort and none is reported. Both geometry arms, LPQ-RGB and frozen ResNet18,
unchanged.

## 5. Declared hypothesis, with direction, before any metric

> **H4.** The participant-level — here recording-level — margin of the best minimap arm over the
> static arm, averaged over the three pairs, is within split noise of zero (|Δ| ≤ 0.03), and is
> smaller than the corresponding margin on the Parkinson drawing cohorts.

A gain here would weaken the study's explanation and would be reported as such, not re-described
as a secondary finding.

## 6. Validation

The shared screening and confirmation seeds, 5 repeats × 5 stratified outer folds × 3 inner folds,
the same SVM grid, balanced class weights, macro F1. Each pair is an independent task slot, and
the three pairs form one contrast family for the Holm correction of H4.

---

## Addendum A — the 20-class problem (19 November 2026)

Written **after** seeing the three declared pairs and **before** computing anything in this
addendum.

### Why

The three pairs of §1 confirmed H4 in direction: the static trace reaches 0.982 and the best
minimap 0.989, a margin of 0.007 against the ±0.03 noise band. But every arm sits above 0.98, so
the comparison has almost no headroom: a large gain was arithmetically impossible, and a reviewer
is right to say that a null under a ceiling is weak evidence.

The fix must not be a search for pairs that are harder, because the pairs would then be chosen by
looking at metrics, which is the one thing the protocol forbids. The canonical use of this dataset
is instead available and was never a choice of ours: **all 20 characters, one multiclass problem**.
It is harder by construction, it uses every one of the 2,858 recordings, and nothing about it was
selected after seeing a result.

### Design

- Task: identify the character among 20 classes. Unit: the recording. All 2,858 recordings.
- Partitions: 5 repeats × 5 class-stratified outer folds, 3 inner folds for model selection,
  screening seed 20261119, confirmation seed 20261219 — the same seeds as everywhere else.
- Model: the same SVM grid, balanced class weights, one-vs-one as scikit-learn forms it.
- Representations compared: `static`, `S` and `P`, each as LPQ-RGB 768-D, on the V0 geometry.
- Metric: macro F1 over the 20 classes, averaged over outer folds. Paired comparison across the
  25 outer folds, Wilcoxon signed-rank, no bootstrap: the participant bootstrap of
  `PROTOCOL-common.md` is defined for a binary endpoint and is not reused here.

### Declared hypothesis

> **H5.** With headroom restored (static macro F1 expected well below the 0.98 of the pair task),
> the margin of the best minimap over the static trace remains within ±0.03.

A margin above 0.03 here would contradict the study's explanation and would be reported as such.
