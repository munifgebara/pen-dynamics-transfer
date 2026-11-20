# Shared protocol — fixed before any PDM2 model was evaluated (2026-11-19)

Everything below was decided after reading the dataset dictionaries, inspecting raw files,
auditing channel ranges and looking at rendered images, and **before** fitting any classifier
or computing any class-conditional statistic. Each cohort then adds its own file:
[ParkinsonHW](PROTOCOL-parkinsonhw.md), [Zhu et al.](PROTOCOL-zhu.md),
[Drotár–Dobeš](PROTOCOL-drotar.md), [SVC2004](PROTOCOL-svc2004.md).

The question this study answers is the one the VISAPP 2027 paper left open and the reviewers
asked for: **does encoding pen dynamics in the image carry information in cohorts other than
PaHaW, and where?** A negative answer is a result; it is reported as such.

## 1. Representation — unchanged from the paper

512 × 512 canvas, 20 px margin, contact-only segments, 4 px stroke, 3× supersampling with
Lanczos reduction, within-recording p05/p95 normalisation, channel range 30–220, `log1p`
speed, circular centring of azimuth, one RGB assignment per triple. Descriptor: LPQ-RGB,
768-D, 64 px, 5 × 5 window. None of these is tuned anywhere in this project.

Which of the nine encodings a cohort may render is decided **by its channels**, never by a
result. A cohort without azimuth does not get an azimuth encoding, and nothing is
substituted for a missing channel.

## 2. Geometry arms

Two, declared in advance, following lesson 3 of `docs/04-licoes-pahaw-diagramo.md`:

| id | canvas geometry | stroke |
|---|---|---|
| **V0** (primary) | fitted per recording, as the paper | 4 px |
| V3 | fixed physical scale per task, as DiaGraMo addendum A | 8 px |

Fixed scale: for each task slot, `px_per_unit = 472 / p99` of the larger contact extent over
all recordings of that slot — a label-free quantity — with every contact bounding box centred
on the canvas and anything outside it clipped and counted. V3 preserves absolute size within
a task, which is what reviewer 1 asked about and what helped on DiaGraMo; V0 remains primary
because it is what the paper reports.

## 3. Reading repairs — two rules, applied to every cohort

The renderers assume PaHaW's strictly increasing millisecond clock. Implemented in
`src/pdhms_restart/sampling.py`, counted per recording in every audit:

1. **Duplicate timestamps** are collapsed to the last sample of the run.
2. **A time step that is non-positive, or larger than ten times the recording's own median
   step, breaks the stroke.** A synthetic pen-up sample is inserted inside that step, which
   drops exactly one segment and leaves its neighbours intact. The threshold is a multiple of
   the recording's own median, so it follows the device rate and uses no cohort statistic and
   no label.

Rule 2 replaces the per-cohort ad-hoc handling an earlier draft would have needed: a clock
that jumps backwards and a pause during which samples were not stored are the same thing for
a renderer — two samples that are not consecutive in one continuous movement.

## 4. Vertical axis

Drotár–Dobeš, SVC2004 and ParkinsonHW store a tablet `y` that increases **upward**, while an
image row index increases downward, so the readers negate `y`. The evidence is in
`runs/visual_check/`: before the negation the Drotár–Dobeš recordings render mirrored, and
after it they read as the Slovak sentence *V lete bude teplo a sucho*; ParkinsonHW agrees
with the orientation of the authors' own plots in `hw_drawings/`. Zhu et al. is **not**
negated — those are Android screen coordinates, which already increase downward.

A vertical reflection is rigid and identical for every recording of a cohort, so it cannot
change any contrast computed inside that cohort. It is applied so that the pictures are
legible and so that an ImageNet backbone, trained on upright photographs, sees upright
strokes.

> Incidental finding, recorded because it affects how published figures should be read: the
> PaHaW reader of the paper does not negate `y`, so **every minimap figure in the VISAPP 2027
> paper is mirrored top to bottom** (`runs/visual_check/pahaw_axis.png` shows task 4 reading
> as *les* only after negation). No number in the paper is affected: the reflection permutes
> LPQ histogram bins identically for every image, and both the standardiser and an SVM with
> an isotropic kernel are invariant to a fixed permutation of features. PaHaW is left exactly
> as published so that it keeps working as the regression control.

## 5. Partitions

The **participant** is the observational unit. Folds are stratified on one row per
participant and the assignment is propagated to all tasks and all renderings, so every
recording of a participant falls in the same outer fold.

- 5 repeats × 5 outer folds; 3 inner folds, split by participant, choose hyperparameters.
- Standardisation is fitted on the training portion only, never on validation or test.
- SVM grid, exactly the paper's: linear `C ∈ {0.01, 0.1, 1, 10, 100}`; RBF
  `C ∈ {0.1, 1, 10, 100}` × `γ ∈ {scale, 1e-4, 1e-3, 1e-2}`; balanced class weights; inner
  macro F1 selects.
- Master seed **20261119** for the screening splits, **20261219** for the confirmation splits.
  The two are fixed here so a confirmation can never reuse a screening split.

## 6. Endpoints

- **Primary metric: macro F1.**
- *Recording level*: for each task and repeat the five test folds are pooled and macro F1 is
  computed once; the unweighted mean over repeats and tasks ranks encodings.
- *Participant level*: majority vote over the participant's available tasks, ties to the
  positive class — the rule the paper's Experiment 3 fixes before fitting. A cohort with one
  recording per participant has no fusion step.
- Also reported: accuracy, balanced accuracy, sensitivity, specificity, ROC AUC.

## 7. Statistics

95 % intervals from 10,000 diagnosis-stratified participant bootstrap resamples (seed
20261120); paired contrasts by participant-wise swap randomisation, 10,000 patterns (seed
20261121), all repeats and tasks of a participant moving together; Holm correction inside
each declared family. Effect size with interval is reported, never a bare *p*.

## 8. Experiments, declared in order

- **E1 — encodings.** One independent nested SVM per encoding and task. Family: every
  dynamic encoding against static, at each endpoint.
- **E2 — training-only selection and spatial controls.** The encoding is chosen **inside each
  outer training set** by mean inner macro F1, so the reported figure estimates "pick a
  minimap", not "pick the best minimap in hindsight". Spatial controls circularly shift the
  signals along the stroke: if the gain survives the shift, it does not come from *where* the
  signal sits on the trace.
- **E3 — competitive pipelines.** Four arms on identical folds: LPQ static, LPQ
  training-selected encoding, 83 kinematic/pressure attributes + SVM, frozen ImageNet
  ResNet18 (512-D) + L2 logistic head. Family of six pairwise contrasts, Holm.
- **E4 — confirmation.** Whatever E2/E3 leaves as the leading minimap arm is re-run on the
  **fresh** splits of seed 20261219, against static and against the kinematic baseline. Per
  `docs/02`, split-to-split variation is ±0.03 macro F1, so nothing counts as a gain until it
  survives here.

## 9. Stop rules, written before the results

- A difference smaller than 0.03 macro F1 is reported as **no detectable difference**,
  whatever its *p*, because that is the observed split-to-split noise.
- If E1 ranks a dynamic encoding above static but E2's training-only selection does not, the
  conclusion is that the encoding **cannot be chosen**, and that is what gets reported.
- If the geometry arm V3 is not above V0 in a cohort, V3 is dropped for that cohort rather
  than reported as an option.
- No cohort is dropped after seeing its results, and no "best cohort" is selected. Every
  cohort entered here is reported, including the ones where the method does nothing.

## 10. Regression control

`src/pdhms_restart/` gains four readers, `sampling.py` and `scaled_image.py`, and
`evaluation.run_nested_cv` gains an optional `positive_label` argument whose default keeps
PaHaW's `PD`. Nothing else changes. The control is the paper's own PaHaW numbers at the
participant level over T2–T4: minimap 0.6449, static 0.6143, kinematic 0.6279,
ResNet18 0.6021. A divergence is a bug, not a finding.

---

# Addendum B — how the geometry arm enters the confirmation (fixed 2026-11-19, before E4 was run)

E1 left the two geometry arms in different places in different cohorts: on ParkinsonHW every
V3 − V0 difference is positive and three of them clear the 0.03 rule at the participant
endpoint (static +0.092, P +0.108, S +0.084, SPG +0.052, none surviving Holm); on Zhu and on
Drotár–Dobeš V3 is at or below V0. Per §9 the arm is therefore not dropped, but picking V3
for one cohort because it looked better there is exactly the hindsight this project refuses.

**Decision: the geometry stops being a declared arm and becomes part of the training-only
choice.** Two further arms join Experiment 3 for the confirmation run, with the same recipe
as their V0 counterparts except that the candidate set spans **both geometries**:

- `lpq_selected_geo` — LPQ + SVM over {V0, V3} × dynamic encodings;
- `resnet18_selected_geo` — frozen ResNet18 + L2 logistic over the same candidates.

Everything is still chosen inside each outer training set by mean inner macro F1, so these
arms estimate "let the training data pick the geometry and the encoding", which is the thing
a practitioner would actually do. The four original arms are kept unchanged so the
confirmation can be read against the screening run.

**E4 therefore re-runs six arms on the fresh splits of master seed 20261219.** The primary
reading stays the one §9 fixes: a difference below 0.03 macro F1 is no detectable difference,
and a screening gain that does not reappear here is reported as not confirmed.

---

# Addendum D — the capture-artefact floor in every cohort (fixed 2026-11-19, before D1 was run)

ParkinsonHW turned out to be separable from two numbers that contain no handwriting at all
(`protocols/PROTOCOL-parkinsonhw.md`, addenda B and C). A hazard that large cannot be left as
a property of one dataset, and a positive result in another cohort means much less until the
same floor has been measured there.

**D1 runs two further arms in every clinical cohort, on the confirmation splits, beside the
four competitive pipelines:**

- `capture_artifact` — median contact time step and `log10` of the clock origin. Neither can
  be produced by how a person writes, so whatever this arm reaches is pure artefact.
- `acquisition_nuisance` — those two plus sample count, duration, and the mean and standard
  deviation of the contact step. In a Parkinson cohort duration and sample count are partly
  clinical, so this arm is a **mixture** and is read as an upper bound, never as a floor.

**How it is read, written before it was run.** A cohort whose `capture_artifact` arm sits near
its class-imbalance baseline has no detectable capture shortcut and its headline contrast
stands as reported. A cohort where that arm approaches the real arms has its headline contrast
restated as *not separable from acquisition*, whatever its interval. This applies to every
cohort in the study, including the ones where the method already looks good — the check exists
to be able to lose, not to decorate a result that was going to be reported anyway.

# Addendum E — the null-channel probe (fixed 2026-11-20, before N1 was run)

Written before the run. None of it had been computed when it was written.

## Why the controls already in the protocol cannot answer this

The spatial controls of §8 shift and permute the **real** signal values along each stroke. They
preserve every per-stroke marginal and destroy only position, which is what makes them a test of
*where* the signal sits. By construction they cannot detect a gain that comes from the **act of
adding a channel that varies along the trace** at all: they still paint the real values, so a
descriptor that merely responds to colour variation rather than to its content scores the same on
the authentic and the controlled images. Nothing in the protocol, and nothing we have found in this
literature for Gramian angular fields, recurrence plots or trajectory rasterisation, tests that.

## The probe (N1)

Replace the dynamic signal with a channel that carries no information about the writer and change
nothing else: the same geometry, the same contact rule, the same within-recording 5th/95th
percentile normalisation, the same `[30, 220]` channel range, the same descriptor, the same folds,
the same selection procedure, the same statistics. Three null channels, bracketing smoothness:

* `index` — acquisition order, normalised to a ramp from 0 to 1 over the recording. No kinematics,
  no pressure, no tilt. It is the **weakest** of the three nulls: it still encodes how the trace was
  parameterised in time, so a gain here is not quite nothing.
* `noise_ar1` — a seeded AR(1) sequence whose lag-1 autocorrelation is estimated from that
  recording's own real signal, so it is matched in smoothness to what the method normally paints.
  It inherits exactly **one scalar** from the recording, its autocorrelation, and nothing else. The
  seed is a hash of the recording's relative path, so it is label-free and reproducible.
* `noise_white` — the same, with autocorrelation zero. No information and maximal spatial
  frequency.

Nulls are written into the signal column the renderer passes through untransformed, so the
synthetic channel takes the identical normalisation and rasterisation path a real one takes. The
frozen renderer is not modified.

## H6, registered with its direction

If the gain is information carried by the dynamic channel, **every null channel scores at the
static baseline of its own descriptor, within the declared ±0.03 band.** On the cohort this runs on
first that means `lpq_null_* - lpq_static` and `resnet18_null_* - resnet18_static` are each at most
+0.03.

## H7, the alternative, with equal standing

If the gain comes from adding a varying channel — more texture for a local descriptor, more colour
variance for a pretrained backbone — then **a null channel recovers at least half of the
within-descriptor gain.** On Zhu that gain is +0.109 under LPQ, so H7 predicts a null channel at
+0.055 or more over `lpq_static`.

The two predictions are disjoint and the band between them (+0.03 to +0.055) is declared ambiguous
in advance: a result there is reported as neither.

## What each outcome licenses, written before the numbers

* **H6 holds.** A control the method had not faced, passed. It does not create a new claim; it
  removes an alternative explanation for an existing one, and it is reported as a control.
* **H7 holds.** The reported gain on this cohort is not evidence that pen dynamics were encoded,
  and the finding applies to every method in this family that adds a channel. This would be the
  more important result and the less comfortable one. It is reported either way.
* **Between the two.** Reported as inconclusive, with the interval.

## Cohort order and stop rule

**Zhu first**, because it carries the largest reported gain in the study and has a single dynamic
signal, so the real minimap arm and each null arm have one candidate each and the comparison needs
no selection. Both split families are run. The probe extends to the clean ParkinsonHW sub-cohort
only if the Zhu result falls outside the ±0.03 band in either direction; a null result on 58
participants is reported as one cohort's control and nothing more.

**Declared limitation.** 58 participants, 116 recordings. Whatever this shows, it shows on one
small cohort, and H7 holding here would require the other cohorts before any general claim.

## Addendum E — what N1 found on Zhu (20 November 2026, after the run)

Participant macro F1, confirmation splits (screening agrees throughout and is in `RESULTS.md`):

| arm | LPQ | frozen ResNet18 |
|---|---|---|
| static trace | 0.6272 | 0.8926 |
| real minimap (speed) | **0.7362** | 0.8787 |
| null: acquisition order | 0.6561 | 0.9137 |
| null: AR(1), smoothness-matched | 0.6125 | 0.8860 |
| null: white noise | 0.6154 | 0.8996 |

**H6 holds under LPQ, and it is a control the method had not faced.** The real speed channel gains
+0.109 over the static trace (CI +0.036 to +0.189, p = 0.006). The three null channels gain +0.029,
−0.015 and −0.012, every interval across zero, every p ≥ 0.29. The gain is in what the channel
contains, not in the act of adding a channel. H7 predicted at least +0.055 from a null and is
refused.

The +0.029 from the acquisition-order ramp sits at the edge of the ±0.03 band. That is the null the
addendum declared weakest, because a ramp still encodes how the trace was parameterised in time.
It is reported at the edge rather than rounded into the null group.

**Under the frozen backbone the question is moot, because there is no encoding gain to explain.**
The bare trace reaches 0.8926 and the real minimap 0.8787 (contrast +0.014 for the static trace,
p = 0.64). Every null is in the same place. Nothing painted on the stroke changes what this
descriptor does on this cohort.

### The consequence for the headline margin, measured rather than inferred

Zhu's reported Δ of +0.252 is the best minimap arm (ResNet18, 0.8787) over `lpq_static` (0.6272).
This run separates that into two quantities that the definition had added together:

* an **encoding** gain of **+0.109**, under LPQ, which no null channel reproduces and which the
  spatial controls remove;
* a **descriptor** gain, of which the clearest measurement is that the backbone's *bare trace*
  beats the LPQ minimap by **+0.156** (CI +0.061 to +0.261) and the backbone's own minimap by
  +0.014.

The headline number is the sum, attributed to the encoding. This is the second cohort where a
within-descriptor baseline removes the ResNet18 margin, after DiaGraMo (addendum C), and the first
on confirmation splits. `resnet18_static` on the clean ParkinsonHW sub-cohort is the remaining
measurement and is not run here.

### An unregistered reading, flagged as such

The study's rule says the encoding helps when the label is not already in the shape. On Zhu the
task fixes the figure, so the premise was taken to hold. The backbone reads the label off the bare
trace at 0.893, so for *that* descriptor the shape does carry the label on this cohort. If this
survives the other cohorts, then "the label is not in the shape" is a property of the
**descriptor**, not of the task, and the rule has to be stated relative to one. That is an
interpretation of one cohort of 58 participants, it was not registered, and it is recorded here as
a hypothesis for a later study rather than as a finding.
