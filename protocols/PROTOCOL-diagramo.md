# Protocol — DiaGraMo

Fixed on 19 November 2026, **before any DiaGraMo classifier of this project was fitted**.
Everything below was decided from file structure, the dataset's own documentation, signal ranges
and rendered images. No class-conditional statistic and no metric was consulted.

Common decisions that apply to every cohort of this study — rendering parameters, descriptor,
nested design, fusion, bootstrap, randomisation, spatial controls and the capture-artefact floor —
are in [`PROTOCOL-common.md`](PROTOCOL-common.md) and are not repeated here. This file records
only what is specific to DiaGraMo.

## 0. Why this cohort, and what it is for

DiaGraMo is the largest cohort of the study and the second, after Drotár–Dobeš, to carry every
channel the nine encodings need. It has one property no other cohort has: **within a single
cohort, a single acquisition setup and a single population, it elicits both kinds of task** —
ten graphomotor tasks where the target figure is imposed, and four tasks whose produced shape is
chosen by the child. That makes it the one place where the study's central hypothesis can be
tested without changing anything else.

An earlier, independent study of this same collection is in `../reference/diagramo/`. It is
reference material, not a constraint: its counts are used as a cross-check on the reader, and
its results are not reused.

## 1. Cohort and labels

- Source table: `data/processed_data/cognitive_test_data/cognitiveTestCSV2data_cleaned.csv`,
  semicolon-separated, first row per `id_participant`.
- Retained: `flag_to_omit_total == 0` **and** `group ∈ {0, 1}`. The dataset's own exclusion flag
  is used as published; this study does not define an exclusion rule of its own.
- Label: `group == 1` → `HD` (handwriting disabilities, **positive class**); `group == 0` → `TD`
  (typical handwriting development).
- Participant ids that appear among the `.svc` files but not in the cognitive table are excluded.
- Expected after filtering: **273 children with at least one recording, 3,796 recordings**, which
  reproduces the counts of the independent study in `reference/diagramo/`. A different count means
  the local archive is a different edition and this protocol does not apply to it.
- Recordings listed in `info/distorted_data.xlsx` are **kept**. Their annotations (extra content,
  spiral connection, wrong direction) describe how a child performed the task and may themselves
  be related to the diagnosis; discarding them could bias the comparison in the direction of the
  hypothesis.

## 2. Tasks

Source tasks 3/4 (dictation) and 15/16 (copy) are the grade-3 and grade-4 versions of one task,
so each pair shares a slot and every child has at most one recording per slot. Fourteen slots:

| slot | task | slot | task |
|---|---|---|---|
| 1 | RCFT recognition | 8 | lower loops, fast |
| 2 | RCFT recall | 9 | rainbow, fast |
| 3 | dictation | 10 | combined loops, fast |
| 4 | big spiral, fast | 11 | small spiral, precise |
| 5 | small spiral, fast | 12 | lower loops, precise |
| 6 | saw, fast | 13 | combined loops, precise |
| 7 | upper loops, fast | 14 | copy |

Three task sets are declared, and all three are reported:

- **`all14`** — every slot. Primary.
- **`graphomotor`** — slots 4–13. The target figure is imposed by the task, so the produced shape
  varies little between children.
- **`writing`** — slots 1, 2, 3, 14. Content is writing or recalled drawing, so the produced shape
  varies with what the child wrote or remembered.

## 3. Declared hypothesis, with direction, before any metric

The study's working explanation of its earlier cohorts is that **a minimap helps when the label is
not already in the shape**. Parkinson spirals (shape imposed, dynamics discriminate) gain; free
children's handwriting (shape carries the label) does not; skilled signature forgeries (shape
copied deliberately) gain.

DiaGraMo tests this within one cohort. Declared before running:

> **H1.** The participant-level margin of the best minimap arm over the static-trace arm is larger
> on `graphomotor` than on `writing`.
>
> **H2.** On `writing`, that margin is within split noise of zero (|Δ| ≤ 0.03), reproducing the
> Drotár–Dobeš outcome on an independent dysgraphia cohort.
>
> **H3.** The two spatial controls of `PROTOCOL-common.md` cost more macro F1 on `graphomotor`
> than on `writing`; that is, wherever the minimap helps, destroying *where* the signal sits along
> the trace destroys the help.

These are directional predictions, not analysis options. A result in the opposite direction is
reported as a failure of the explanation, not re-described.

## 4. Signal conversion

Source columns are `x, y, time_s, pen_status, azimuth_deg, tilt_deg, pressure` — the column order
of the dataset authors' own `handwriting-sample` 1.0.6 reader. Converted on load to the internal
order `y, x, timestamp, state, azimuth, altitude, pressure`:

- `time_s × 1000` → milliseconds, because `kinematic_features.TIMESTAMP_SECONDS_PER_UNIT` is 1e-3.
- `azimuth_deg × 10` → tenths of a degree, the unit the circular centring assumes.
- `tilt_deg` occupies the altitude slot and is reported as **A**; the dataset documents it as tilt
  on a Wacom Cintiq 16, which is the same quantity the paper's altitude channel encodes.
- `pen_status > 0` → contact. This cohort has an explicit contact flag, so no proxy is needed.
- **`y` is negated.** Tablet `y` grows upward. Without the negation every rendering is mirrored top
  to bottom. Verified by eye on the dictation and copy tasks, where the negated reading is legible
  handwriting and the un-negated reading is not (`runs/visual_check/diagramo_axis.png`). The
  independent study in `reference/diagramo/` did **not** negate, so its images were mirrored. For
  the LPQ arms this is metric-irrelevant — a vertical flip permutes the histogram bins identically
  in every image, and a scaler plus an isotropic-kernel SVM is invariant to a fixed permutation of
  features — but it is **not** irrelevant for the frozen-CNN arm, whose features are not
  flip-invariant. ResNet18 numbers here are therefore not comparable to that study's; LPQ numbers
  are.

## 5. Repairs

The two shared, label-free repairs of `sampling.py` are applied, as in every other cohort:
duplicate timestamps collapsed to the last sample of each run, and a pen-up break inserted inside
any non-positive or over-long time step (over ten times the recording's median positive step).
Both counts are reported per recording in the audit. The independent September study collapsed
duplicates only, which is a second reason its numbers are a cross-check and not a baseline.

## 6. Encodings, geometry and descriptors

All nine encodings, both geometry arms (V0 per-recording fit, V3 fixed physical scale), LPQ-RGB
768-D and frozen ResNet18 512-D, exactly as `PROTOCOL-common.md` fixes them. No parameter is
re-tuned for this cohort.

Accepted without tuning: dictation and copy are wide multi-line texts and are strongly reduced by
the square canvas. This is a known cost of the paper's fixed geometry, it applies to the static
arm and the minimap arms equally, and it is one of the reasons the `writing` subset is reported
separately rather than only inside `all14`.

## 7. Validation

Screening master seed 20261119, confirmation master seed 20261219, 5 repeats × 5 participant-
stratified outer folds × 3 inner folds, the same SVM grid, balanced class weights, inner macro F1
for selection. Primary endpoint: participant-level macro F1 after majority fusion over available
task slots, ties to `HD`. The participant is the unit; every task of a child is in one fold.

## 8. Experiments

E1 encodings, E2 training-only selection plus the two spatial controls, E3 the four competitive
pipelines, E4 confirmation on fresh splits, and the capture-artefact floor of Addendum D. The
three task sets of §2 are reported for E3, E4 and the floor; E1 and E2 are run on `all14`.

Contrast families for Holm correction are declared as in `PROTOCOL-common.md`, with one addition:
the `graphomotor` and `writing` task sets form **one family** for the H1/H3 comparison, so the two
directional tests are corrected together.

---

## Addendum B — completing the schedule of §8 (20 November 2026)

### Status when this addendum was written

E1, E2 on `all14`, E3 and E4 on all three task sets, and the capture floor on `all14` have run,
and **their numbers have been read**. H1 and H2 are therefore already decided and are recorded
here so that nothing below can be mistaken for a test chosen in their light:

> **H1 fails.** The participant-level margin of the best minimap arm over the static arm is
> **+0.030** on `graphomotor` (95% CI $-0.009$ to $+0.070$, Holm-corrected $p = 1.00$) and
> **+0.069** on `writing` (CI $+0.020$ to $+0.119$, $p_{\text{Holm}} = 0.036$) on the confirmation
> splits. The prediction was that `graphomotor` would show the larger margin; the opposite
> happened, and only `writing` clears the noise band. The screening splits agree in direction
> ($+0.026$ against $+0.079$), so this is not one unlucky partition.
>
> **H2 fails.** On `writing` the margin is $+0.069$, outside the declared $\pm 0.03$ band and
> significant after correction, rather than reproducing the Drotár–Dobeš null.

Both are reported as failures of the study's explanation. The explanation is not re-worded to
accommodate them.

One fact about *which arm* carries the failure is recorded because it is a measurement, not an
interpretation: the whole margin on `writing` comes from the **frozen ResNet18** arm. The LPQ arm
sits at or below the static trace in every DiaGraMo task set ($-0.021$ on `all14`, $-0.018$ on
`graphomotor`, $+0.012$ on `writing` — **that last value is a transcription error for $-0.012$,
corrected in Addendum C**), so the descriptor the method was defined with shows no gain anywhere in
this cohort.

### What this addendum runs, and why it is not a new analysis option

§8 already declared that *"the three task sets of §2 are reported for E3, E4 **and the floor**"*,
and H3 is stated over the two task sets. Two scheduled runs were simply not executed:

1. **The capture floor on `graphomotor` and `writing`.** Already scheduled. It matters more now
   than when it was scheduled, because on `all14` the six-feature `acquisition_nuisance` arm
   reaches **0.784** participant macro F1 — above every image arm and above the 83 kinematic
   attributes (0.716) — while the narrow two-feature floor stays at 0.453. Whether the ResNet18
   gain on `writing` sits above that cohort's own nuisance level is the quantity the paper
   declares as primary, and it is currently unmeasured for the subsets.
2. **The two spatial controls on `graphomotor` and `writing`**, which H3 requires and which §8
   scheduled only on `all14` — an internal inconsistency of the original protocol, recorded here
   rather than silently resolved.

Nothing else changes: the same control rendering, the same seeds, the same selection procedure,
the same folds. `scripts/h3_selection_controls.py` gained an optional `task_subset` argument whose
default reproduces the previous behaviour exactly, and the aggregation body moved into a `run()`
function without any change to what it computes.

### Declared limitation of the H3 test, stated before it runs

The controls are implemented for the **LPQ selection arm** only; there is no ResNet18 control arm
in the pipeline. On DiaGraMo the LPQ arm has no gain over the static trace in any task set, so
destroying *where* the signal sits along the stroke can hardly cost anything, whichever task set
it runs on. H3 is therefore being tested on an arm with almost no power here, and will be read
that way: a null result for H3 on DiaGraMo is **not** evidence about the ResNet18 margin that made
H1 and H2 fail. The missing experiment — spatial controls described by ResNet18 — is named as such
in the paper's limitations rather than approximated.

On `all14` the LPQ controls already behave as that reasoning predicts: authentic 0.645, circular
shift 0.669, joint permutation 0.648. Destroying position costs nothing because there is nothing
positional to destroy.

## Addendum C — the ResNet18 spatial controls (20 November 2026)

Written before the run. Nothing in this addendum had been computed when it was written.

### Correction to Addendum B

Addendum B records the LPQ margin on `writing` as `+0.012`. The run gives `lpq_static` 0.6347 and
`lpq_selected` 0.6229, so the value is **-0.012**: the LPQ arm is below the static trace on
`writing`, as it is on the other two task sets. The sign was a transcription error, it contradicted
the sentence it appeared in, and the sentence's claim — the LPQ arm shows no gain anywhere in this
cohort — is what the run supports. The same error reached `paper/main.tex` and is corrected there.

### Status when this addendum was written

Everything scheduled in Addendum B has run and been read, H3 included. H3 is null on both task
sets and was declared in advance to be nearly powerless, for the reason Addendum B gives. The
experiment that addendum named as missing — the spatial controls described by the frozen ResNet18
— is what runs here. It is run now because it is the only direct test of the margin that made H1
and H2 fail, and because the paper currently states its absence as a limitation.

### What runs

The two controls already defined in §6 (circular shift of the signal values along each stroke,
joint permutation within each stroke), rendered by the same function, with the same control seeds,
so the images are bit-identical to those the LPQ controls were computed on. They are described by
the frozen ImageNet ResNet18 already used by the `resnet18_selected` arm — same checkpoint, same
224-pixel preparation, same 512-D global-average-pooling output — and classified by the same
L2-regularised logistic grid. The encoding is chosen inside each outer training set exactly as
elsewhere.

Four arms per task set: `resnet18_static` (the bare trace under this descriptor, which the pipeline
did not previously have as an arm), `resnet18_selected` (authentic minimaps, reusing the existing
`V0_*_resnet18` features), and the two controls. Task sets: `all14`, `graphomotor`, `writing`.

**Splits.** Screening, because the LPQ controls are on screening splits and the comparison that
matters is with them. This is therefore a screening-grade result. Declared now: if a control cost
on `writing` falls outside the ±0.03 noise band on screening, the same run is repeated on the
confirmation splits before any claim is made from it; if it does not, there is nothing to confirm
and the confirmation run is not performed.

**Primary endpoint.** Participant macro F1; contrast `resnet18_selected - resnet18_<control>` per
task set; Holm correction within the family `e5-participant`; the same 10,000-resample
label-stratified participant bootstrap used everywhere.

### H4, registered with its direction

If the ResNet18 margin on the `writing` slots is a localised dynamic effect — the thing this paper
claims a minimap encodes that a summary vector does not — then destroying the correspondence
between position along the stroke and signal value must cost it. **H4 predicts that on `writing`
both controls cost more than +0.03 and fall back to the `resnet18_static` baseline.**

### H5, the alternative, registered with equal standing

Neither control changes the amount of ink, the number of strokes, the extent of the written page or
the per-stroke colour histogram. If the `writing` margin is read off how much a child wrote — the
reading the 0.846 nuisance ceiling on that half supports — then **H5 predicts both controls cost
about zero on `writing`**, and the margin is not evidence about pen dynamics.

The two predictions are distinguishable on this run, which is why it is worth doing. What each
licenses:

* **H4 holds.** The ResNet18 margin is positional. The within-cohort failure of H1 and H2 then
  stands as a failure of the *task-set* account of when the encoding helps, not of the mechanism.
* **H5 holds.** The margin is not positional, and the paper's localisation argument is confined to
  the two cohorts where the LPQ controls already show the cost. The reversal that broke H1 and H2
  then has no dynamic content to explain.
* **Controls score above authentic by more than the noise band.** Read as noise plus the absence of
  positional content, not as evidence that destroying position helps. Any other reading would need
  a mechanism, and we do not have one to offer.

### Declared limitation, before the numbers

The margin under test is +0.069 with a 95% interval of +0.020 to +0.119. A control cost of 0.03 is
near the edge of what this cohort can resolve, so a null on `writing` will be reported as weak
evidence for H5 rather than as a demonstration, and the interval will be given with it. The
`graphomotor` slots are run for contrast and are expected to show little either way, since the
ResNet18 margin there is +0.030 to begin with.

### Addendum C — what it found (20 November 2026, after the run)

Screening splits, participant macro F1, all four arms from one run per task set:

| task set | ResNet18 static | ResNet18 minimap | circular shift | joint permutation |
|---|---|---|---|---|
| all14 | 0.7139 | 0.7082 | 0.7087 | 0.7247 |
| graphomotor (10) | 0.6715 | 0.6599 | 0.6593 | 0.6723 |
| writing (4) | 0.7263 | 0.7188 | 0.6989 | 0.7164 |

**H4 fails.** It predicted that both controls would cost more than +0.03 on `writing` and fall back
to the static baseline. The observed costs are **+0.020** for the circular shift
(CI -0.002 to +0.042, p_Holm = 0.44) and **+0.002** for the joint permutation
(CI -0.021 to +0.025, p_Holm = 1.00). Both are inside the declared noise band and both intervals
cross zero.

**H5 holds, weakly, exactly as declared.** The margin on `writing` is not positional. Addendum C
said in advance that a null here would be weak evidence rather than a demonstration, because the
margin under test is +0.069 with an interval of +0.020 to +0.119 and a cost of 0.03 is near what
this cohort resolves. That is how it is reported.

**The pre-declared confirmation run is not performed.** Addendum C made it conditional on a control
cost outside ±0.03 on `writing`. Neither is. There is nothing to confirm.

### An unregistered observation, and it is the important one

The ResNet18 controls needed a ResNet18 static baseline to be interpretable, so `resnet18_static`
was added as an arm. It did not exist before, and it answers a question Addendum C did not ask:

**Within the ResNet18 descriptor, there is no minimap margin on this cohort in any task set.**
Static 0.7263 against minimap 0.7188 on `writing` (contrast +0.008 in favour of static, CI -0.023
to +0.039, p = 0.64), 0.6715 against 0.6599 on `graphomotor`, 0.7139 against 0.7082 on `all14`.
Three task sets, the same direction, every one a null.

The +0.069 margin on `writing` that broke H1 and H2 is the headline definition of the margin: the
best minimap arm over `lpq_static`. On this cohort the best minimap arm is the ResNet18 one, so
that quantity is the difference between **two descriptors over the same images**, and not between
two encodings under one descriptor. Measured within the descriptor, the encoding adds nothing here.

This is an observation, not a registered endpoint, and it is on screening splits, so it needs its
own registration and its own confirmation run before anything is claimed from it. What it already
licenses is narrower and certain: the account in the paper's "What the failure is" paragraph —
that the writing margin belongs to the ResNet18 arm — is right, and the reason is now visible.

The same definition is used for every cohort in the headline table, and on four of the six the best
minimap arm is the ResNet18 one. Whether those gains survive a within-descriptor baseline is
unmeasured and is not answered here. It needs `resnet18_static` on each cohort, which costs no
rendering, and it needs an addendum of its own first.
