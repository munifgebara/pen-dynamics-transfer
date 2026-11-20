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
`graphomotor`, $+0.012$ on `writing`), so the descriptor the method was defined with shows no gain
anywhere in this cohort.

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
