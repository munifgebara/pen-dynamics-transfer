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

# Addendum F — the within-descriptor baseline in every cohort (fixed 2026-11-20, before F1 was run)

Written before the run. None of it had been computed when it was written. What is already
computed, and what this addendum takes as its starting point, is listed below so that the
declaration cannot be read as having been fitted to the answer.

## What forced this

The study's headline quantity is Δ: the best minimap arm minus `lpq_static`, the bare trace under
LPQ. On the cohorts where the best minimap arm is `resnet18_selected`, that difference spans two
things at once — the channel painted on the trace **and** the descriptor that reads the image.
Addendum C measured the first of those on DiaGraMo (screening splits) and addendum E on Zhu
(confirmation splits), by adding the arm the pipeline had been missing: `resnet18_static`, the bare
trace under the same descriptor and the same model grid as the backbone's minimap arm. On both
cohorts the within-descriptor margin vanished. The remaining cohorts have never been measured this
way, and one of them, the clean ParkinsonHW sub-cohort, carries the second largest Δ in the study.

## What is already known at the time of writing

Confirmation splits, participant macro F1, from runs already in `runs/`:

| cohort | `lpq_static` | best minimap arm | Δ as the paper defines it | `resnet18_static` |
|---|---|---|---|---|
| PaHaW | 0.6345 | 0.6362 (LPQ) | +0.002 | not computed |
| ParkinsonHW, clean sub-cohort | 0.7568 | 0.9249 (ResNet18) | +0.168 | **not computed** |
| ParkinsonHW, full release | 0.5978 | 0.9313 (ResNet18) | +0.334 | not computed |
| Zhu | 0.6272 | 0.8787 (ResNet18) | +0.252 | 0.8926 (addendum E) |
| Drotar–Dobeš | 0.7668 | 0.7771 (LPQ) | +0.010 | not computed |
| DiaGraMo, 14 slots | 0.6584 | 0.7084 (ResNet18) | +0.050 | screening only (addendum C) |
| Character Trajectories | 0.9816 | 0.9892 (LPQ) | +0.008 | not computed |

## The run (F1)

Four arms, on the **confirmation** splits already built for each cohort (master seed 20261219) —
the same splits the headline table reports, so no new partition enters the study:

`lpq_static`, `lpq_selected`, `resnet18_static`, `resnet18_selected`.

Nothing is rendered and no feature is recomputed: `V0_static_resnet18` exists for every cohort and
was built by `h4_baseline_features.py` in the same pass as the minimap embeddings. The clean
ParkinsonHW sub-cohort is run through its own evaluator (`a1_parkinsonhw_source.evaluate`) on the
same confirmation design, as addendum C2 did, with `resnet18_static` added to its arm list.

**Decisive cohorts, named in advance.** Only the three whose Δ exceeds the declared ±0.03 split
noise can decompose into anything: the clean ParkinsonHW sub-cohort (+0.168), Zhu (+0.252) and
DiaGraMo (+0.050). PaHaW, Drotar–Dobeš and Character Trajectories are run for completeness and are
declared non-decisive here, before the numbers: whatever `resnet18_static` does on them, their Δ is
inside split noise and there is nothing to attribute.

## H8, registered with its direction

If Δ measures the encoding, then on each decisive cohort the **within-descriptor margin retains at
least half of Δ**: `resnet18_selected − resnet18_static` is at least +0.084 on the clean
ParkinsonHW sub-cohort, at least +0.126 on Zhu and at least +0.025 on DiaGraMo.

## H9, the alternative, with equal standing

If Δ is mostly a change of descriptor, then on each decisive cohort the within-descriptor margin is
**inside ±0.03 of zero**, and Δ is instead carried by `resnet18_static − lpq_static`, the same bare
trace read by the two descriptors.

The two are disjoint; the band between them (above +0.03 and below half of Δ) is declared ambiguous
in advance and a result there is reported as neither.

## What each outcome licenses, written before the numbers

* **H8 holds on a cohort.** Δ stands as the paper defines it for that cohort, and the backbone
  comparison is reported as a control that the method passed.
* **H9 holds on a cohort.** Δ as defined is not a measurement of the encoding on that cohort. The
  headline table keeps the defined quantity, because that is what the earlier experiments compared,
  and **adds the within-descriptor margin beside it**; the abstract states the within-descriptor
  range, not the across-descriptor one, for those cohorts; and the discussion attributes the
  remainder to the descriptor, naming `resnet18_static − lpq_static` as the measurement.
* **Mixed across cohorts.** Each cohort is reported by its own outcome. No cohort's result is
  generalised to another.
* **Between the bands.** Reported as inconclusive for that cohort, with the interval.

## Stop rule, written before the results

This is the last experiment on this question. If H9 holds, nothing further is run to rescue the
number: no new encoding, no new geometry, no new backbone, no re-rendering. The paper reports the
decomposition and says which quantity is which. If H8 holds, the same — the measurement is made
once, on the splits already declared, and reported whichever way it comes out.

**Declared limitation.** `resnet18_static` is one descriptor's bare-trace baseline, and the
descriptor is a frozen ImageNet backbone with a linear head. A within-descriptor margin of zero
says the encoding adds nothing *that this descriptor reads*; it does not establish that the channel
carries nothing, and addendum E's LPQ result on Zhu shows the two questions can answer differently.

## Addendum F — what F1 found, in every cohort (20 November 2026, after the run)

Participant macro F1, confirmation splits. ParkinsonHW is the clean sub-cohort; its full release,
run beside it, is given below the table.

| cohort | LPQ static | LPQ minimap | Δ LPQ | R18 static | R18 minimap | Δ R18 | descriptor |
|---|---|---|---|---|---|---|---|
| ParkinsonHW, clean | 0.7568 | 0.8432 | **+0.086** | 0.9109 | 0.9249 | +0.014 | +0.154 |
| Zhu | 0.6272 | 0.7362 | **+0.109** | 0.8926 | 0.8787 | −0.014 | +0.265 |
| DiaGraMo | 0.6584 | 0.6373 | −0.021 | 0.7196 | 0.7084 | −0.011 | +0.061 |
| Drotár–Dobeš | 0.7668 | 0.7771 | +0.010 | 0.8248 | 0.7619 | −0.063 | +0.058 |
| PaHaW | 0.6345 | 0.6362 | +0.002 | 0.6194 | 0.6300 | +0.011 | −0.015 |
| Character Trajectories | 0.9816 | 0.9892 | +0.008 | 0.9951 | 0.9962 | +0.001 | +0.013 |

ParkinsonHW, full release: 0.5978 / 0.7514 (+0.154) under LPQ, 0.9073 / 0.9313 (+0.024) under the
backbone, descriptor +0.310.

**H8 is refused on all three decisive cohorts; H9 holds on all three.** The registered thresholds
were at least +0.084 on the clean ParkinsonHW sub-cohort, +0.126 on Zhu and +0.025 on DiaGraMo. The
measured within-backbone margins are +0.014, −0.014 and −0.011 — all inside the ±0.03 band H9
named, none within reach of H8. The largest within-backbone margin anywhere in the study, including
the two non-decisive cohorts and the full ParkinsonHW release, is +0.024.

**The rule survives, under one descriptor and with smaller numbers.** Under LPQ the ordering that
the cross-cohort rule is built on is unchanged: +0.086 and +0.109 on the two cohorts whose task
fixes the figure, +0.002, +0.008 and +0.010 on the three whose shape carries the label. The
headline Δ of +0.168 and +0.252 is therefore roughly twice the encoding effect; the remainder,
+0.154 and +0.265, is the same bare trace read by a different descriptor. This is what the addendum
said in advance it would license: Δ stays in the table because the earlier experiments compared it,
the within-descriptor margin is printed beside it, and the abstract now states the second.

**DiaGraMo loses its intermediate position.** Its Δ of +0.050 put it between the two groups, which
is where the cohort that mixes both regimes should sit. Its within-descriptor margin is −0.021,
which puts it with the nulls. The intermediate position was an artefact of the baseline, and the
one cohort built to interpolate between the regimes does not.

### Two unregistered observations, flagged as such

* **The descriptor advantage is not a constant.** If the backbone simply read bare traces better
  than LPQ, the last column would be flat. It is +0.265 and +0.154 on the two cohorts carrying the
  headline gains, +0.061, +0.058 and +0.013 on three others, and **−0.015 on PaHaW**, the cohort
  the method was first reported on. The backbone's advantage is largest exactly where Δ is largest.
  What those two cohorts have that the others do not is a static trace that suits ImageNet
  features, and that, rather than the painted channel, is most of what Δ measures.
* **Drotár–Dobeš.** The backbone's bare trace reaches 0.8248, above every arm reported for that
  cohort (minimap 0.777, kinematic 0.783, LPQ static 0.767), and painting a channel on it costs
  −0.063 — the largest negative margin in the study. Nothing follows from it: that cohort's capture
  floor is 0.929, above all of it. Recorded here, not in the paper.

### What was not done

The stop rule holds. No new encoding, geometry, backbone or rendering was tried to recover the
number, and none will be under this addendum. The result is reported as measured.

---

# Addendum G — measuring the split noise instead of asserting it (fixed 2026-11-21, before G1 was run)

Written before the run. None of it had been computed when it was written.

## What forced this

§9 of this protocol, rule 3 of the project rules and the paper all read results through one constant:
**a difference below 0.03 macro F1 is no detectable difference.** Everything hangs off it. The
headline Δ of three cohorts is declared null because it sits inside that band; the one
Holm-surviving geometry contrast is dismissed because it sits inside it; the whole "when does this
work" section is a sorting of cohorts into inside and outside.

That constant was inherited from the VISAPP work and has never been measured in this study. Two
master seeds exist — screening 20261119 and confirmation 20261219 — which give one difference per
cohort. One difference is not a spread. Every "within the band" sentence in the paper therefore
rests on a number nobody here has estimated, and it could be too wide (claims thrown away that the
data supports) or too narrow (nulls reported as gains).

A third seed would not fix it either: it would give two differences. What is needed is a
distribution.

## What G1 runs

The four competitive arms of Experiment 3 — `lpq_static`, `lpq_selected`, `kinematic83`,
`resnet18_selected` — on each cohort, under **twenty fresh master seeds**, reusing the feature
archives already in `runs/*/features/`.

**Nothing is rendered and no feature is recomputed.** No arm is added, no encoding, geometry,
descriptor or model grid changes, and the selection rule inside each outer training set is
untouched. The only thing that varies is the participant-stratified assignment of subjects to
folds. The study writes only new paths: `runs/<cohort>/splits/g1_<seed>.json` and
`runs/<cohort>/g1_split_noise/`.

**The seeds, fixed here before the run:** 20270101, 20270102, 20270103, 20270104, 20270105,
20270106, 20270107, 20270108, 20270109, 20270110, 20270111, 20270112, 20270113, 20270114,
20270115, 20270116, 20270117, 20270118, 20270119, 20270120. Twenty consecutive integers, so that
the list cannot be curated after the fact.

**The cohorts:** Zhu, Drotár–Dobeš, PaHaW, DiaGraMo, Character Trajectories and the full
ParkinsonHW release, plus the **clean ParkinsonHW sub-cohort**, which is the one the paper
reports for that base. Seven runs of twenty seeds.

## What is measured

Per cohort and per seed, the participant macro F1 of each arm, and from those:

1. **Δ under a fixed arm.** The minimap arm is **not** re-chosen per seed — that would be
   selection on the split and would inflate every Δ. The arm identity is fixed per cohort now,
   from the already-reported confirmation result, and Δ is `that arm − lpq_static` under every
   seed. The arms so fixed, with the Δ each one already reports: `lpq_selected` for PaHaW
   (+0.002) and Drotár–Dobeš (+0.010), `resnet18_selected` for Character Trajectories (+0.015),
   DiaGraMo (+0.050), the clean ParkinsonHW sub-cohort (+0.168), the full ParkinsonHW release
   (+0.334) and Zhu (+0.252).

   Four of those seven sit inside the ±0.03 band and are reported as nulls, and DiaGraMo sits
   just outside it. Those five are what this measurement can actually overturn, in either
   direction, which is the point of running it.
2. **The spread of Δ**: standard deviation, and the 5th and 95th percentiles over the twenty
   seeds.
3. **The spread of each arm's own score**, to separate "the arms move together" from "the
   difference moves".
4. A re-picked-per-seed Δ as well, reported **beside** the fixed-arm one and labelled as the
   biased comparator it is, because the gap between the two is the size of the selection effect
   the protocol spends its structure avoiding.

## How it is read, written before it was run

1. **The reported numbers are not replaced.** Not by the seed median, not by anything. The
   twenty seeds estimate a spread; they do not re-estimate a result. Any other rule would be
   seed-shopping with extra steps.
2. **If the measured spread is wider than ±0.03 in a cohort**, the reading rule for that cohort
   is restated at the measured width and every claim that leaned on the narrower band is re-read
   against it. This direction can only retract claims, never create them.
3. **If the measured spread is narrower than ±0.03**, the band stays at 0.03 in the paper. A
   wider band is the conservative choice and the study does not get to tighten its own reading
   rule after seeing which way that would help. The measurement is reported; the rule does not
   move in the favourable direction.
4. **If a reported Δ falls outside the 5th–95th percentile of its own seed distribution**, that
   is reported as the reported split having been unusual for that cohort, with both numbers
   printed. The reported number stays and the distribution goes beside it.
5. **No seed is dropped and none is added**, whatever any of them returns, including a seed that
   fails to converge or produces a degenerate fold — such a case is reported as itself.
6. **If nothing contradicts anything**, that is the result: the band stands as measured rather
   than asserted, which is a smaller claim than it sounds and is worth stating only because it
   was not true before.

## The control on G1 itself (run 2026-11-21, with Zhu and PaHaW complete and the rest in flight)

G1 builds its own split files, which the other steps do not: they read the two that `h1` wrote.
A measurement whose splits are built by a second code path measures that path as much as it
measures the evaluation, so the path was validated before any result was read.

**The control.** Feed G1's builder the confirmation master seed, 20261219, and it must reproduce
`runs/<cohort>/splits/confirmation.json`, the file every reported confirmation number was computed
from. Not approximately -- exactly, since both call the same `build_splits`.

**Result: identical in all six cohorts, outer partitions and inner folds alike.** So a gap between
a reported margin and its seed distribution is a property of the split that was drawn, not of how
G1 draws splits.

One bug was found and fixed before the study ran, and it is recorded because it was silent rather
than loud: G1 first read the metadata with a bare `read_csv`, which infers `int64` for PaHaW's
zero-padded `subject_id` and turns `00001` into `1`. The split file then named participants the
evaluator could not find, which empties every training fold without any wrong number appearing --
it only surfaced as a division by zero further down. G1 now reads through `load_metadata`, as the
evaluator does, and asserts that the two sides agree on who the participants are before spending
twenty minutes on a cohort.

**Where the result is reported.** In the paper, not only here. The author was asked before the
numbers were in, which is the only time that question can be answered without the answer depending
on what the numbers turned out to be.

**One caveat on reading rule 4, stated before the full result.** Rule 4 fires when a reported
margin falls outside the 5th-95th percentile of its own seed distribution. Where that distribution
is very tight -- Character Trajectories has 853 units and its spread across seeds is a few
thousandths -- almost any difference falls outside it, and "outside" then says nothing about
whether the difference matters. The rule is not changed: it still fires, and the fact is still
reported. The absolute gap is reported beside it, so that a gap of $0.001$ is not read as a gap of
$0.03$.

## What is not done under this addendum

No new encoding, geometry, backbone, descriptor or rendering. No cohort is added, none is split
differently, no recording is dropped. The twenty seeds are a measurement of the evaluation, not a
search over it, and the stop rule of Addendum F continues to hold: nothing here may be used to
recover a number that came out unfavourable.

## Addendum G — what G1 found, in every cohort (21 November 2026, after the run)

The design ran as registered: seven cohort variants times twenty seeds = **140 runs, 20 of 20 in
every variant, zero failures**, so reading rule 5 has nothing to record. Nothing was rendered;
only the fold assignment varied. The table below is `runs/addendum_g_table.csv`, written by
`scripts/g2_split_noise_report.py`.

| cohort (units) | arm | reported Δ | seed mean | sd | p05 | p95 | half-width | reported inside p05–p95 |
|---|---|---|---|---|---|---|---|---|
| Character Trajectories (853) | `resnet18_selected` | +0.0146 | +0.0124 | 0.0014 | +0.0099 | +0.0141 | **0.0021** | no (above, by 0.0005) |
| DiaGraMo (273) | `resnet18_selected` | +0.0499 | +0.0370 | 0.0146 | +0.0182 | +0.0574 | 0.0196 | yes |
| Drotár–Dobeš (120) | `lpq_selected` | +0.0103 | +0.0318 | 0.0121 | +0.0159 | +0.0494 | 0.0167 | **no (below, by 0.0056)** |
| PaHaW (75) | `lpq_selected` | +0.0018 | −0.0057 | 0.0228 | −0.0374 | +0.0220 | 0.0297 | yes |
| Zhu (58) | `resnet18_selected` | +0.2515 | +0.2302 | 0.0219 | +0.1920 | +0.2537 | **0.0308** | yes |
| ParkinsonHW, full (76) | `resnet18_selected` | +0.3335 | +0.2839 | 0.0363 | +0.2449 | +0.3495 | **0.0523** | yes |
| ParkinsonHW, clean (51) | `resnet18_selected` | +0.1681 | +0.1452 | 0.0348 | +0.0925 | +0.2036 | **0.0556** | yes |

### The rules applied, in their own order

**Rule 1** — no reported number is replaced anywhere, in the paper or here. Every figure in the
"reported Δ" column above is still the figure the paper gives.

**Rule 2** (measured spread wider than ±0.03 → restate the rule at the measured width, re-read
what leaned on it) **fires in three variants**: Zhu at 0.0308, the full ParkinsonHW release at
0.0523 and the clean sub-cohort at 0.0556. Re-reading their claims at those widths **retracts
nothing**: the margins are +0.2515, +0.3335 and +0.1681, which are 8.2, 6.4 and 3.0 times the
half-width they must clear. The band was too narrow exactly where the effects are far too large
for that to matter.

**Rule 3** (measured spread narrower → the band does not move) applies to the other four:
Character Trajectories 0.0021, Drotár–Dobeš 0.0167, DiaGraMo 0.0196, PaHaW 0.0297. The paper
keeps reading those against ±0.03, which is the conservative direction and the one the rule was
written to force.

**Rule 4** (reported Δ outside its own 5th–95th percentile → report the split as unusual, print
both) **fires twice**, and the two cases are not alike.

- **Character Trajectories, by 0.0005.** Reported +0.0146 against a distribution of
  [+0.0097, +0.0144] whose sd is 0.0014. This is precisely the case the caveat above anticipated
  before the numbers were in: 853 units make the distribution so tight that almost any difference
  falls outside it. The rule fires, the fact is recorded, and the absolute gap is recorded beside
  it so that 0.0005 is not read as 0.03.
- **Drotár–Dobeš, by 0.0056, and this one has substance.** Reported +0.0103 against
  [+0.0107, +0.0519]: the drawn confirmation split produced **the lowest margin of all
  twenty-one draws**, and the seed distribution centres at +0.0318 — at the edge of the band the
  paper reads this cohort's null against. Both halves of the difference moved the same way: the
  drawn split put `lpq_static` 0.0080 *above* its seed mean (0.7668 against 0.7588) and
  `lpq_selected` 0.0135 *below* its own (0.7771 against 0.7906), a split that happened to flatter
  the bare trace and penalise the minimap arm at once.

**Rule 5** — zero failed seeds, nothing to carry.

**Rule 6** (if nothing contradicts anything, that is the result) — **not reached.** Rule 4 fired
with substance on Drotár–Dobeš, and that is a retraction-direction finding.

### What the Drotár–Dobeš shift does and does not change

It does **not** move that cohort out of the null group, and the measurement says so rather
sharply. Taking every draw of both groups as its own number, the sixty null draws (Drotár–Dobeš,
PaHaW, Character Trajectories) top out at **+0.0519** and the forty gain draws (Zhu, clean
ParkinsonHW) bottom out at **+0.0681**: a hundred independent redraws, and the two groups
**never overlap**, with +0.0162 of clearance between their extremes. The rule the study is about
is the most reproducible thing in this table.

What it does change is narrower and must be said anyway: *that cohort's* margin being "inside the
±0.03 band" is a property of the split that was drawn. On fresh splits it centres at +0.032, so
Drotár–Dobeš is the band's edge rather than its middle, and the paper's bound on the nulls —
"at most +0.010" — is a bound on the drawn splits, not on the cohort.

### DiaGraMo, which the measurement happens to support

Reported +0.0499, seed mean +0.0370, range +0.0079 to +0.0596, with **7 of 20 draws inside the
±0.03 band**. The paper already reads DiaGraMo with the nulls rather than between the groups, on
the strength of its −0.021 within-descriptor margin under LPQ; the seed distribution is consistent
with that reading, since a third of fresh splits put its headline margin inside the null band
outright. This was registered as one of the five findings the measurement could overturn in either
direction; it moved in the direction the paper already argued, which is worth no more weight than
that.

### The fixed arm, and what re-picking it would have bought

The comparator of item 4 of "What is measured", labelled as the biased quantity it is. Re-picking
the better of the two selected arms per seed, instead of fixing it to the one already reported,
inflates the mean Δ by **+0.0279 on PaHaW**, by +0.0006 on Drotár–Dobeš and by **0.0000
everywhere else** — in those five the fixed arm wins at every one of the twenty seeds, so there is
nothing for a re-pick to take.

PaHaW is the exception, and the reason is worth recording: there the ResNet18 arm outscores the LPQ
arm at **17 of 20 fresh seeds**, by +0.025 on average, while the drawn confirmation split is one of
the three where LPQ wins. So PaHaW's reported "best minimap arm" is an identity the split decided.
It changes no conclusion — the margin is a null inside the measured band under either arm (+0.002
reported under LPQ, −0.004 under the backbone, seed means −0.006 and about +0.019) — but it is the
one cohort here where a reported arm label should not be read as a property of the cohort. It is
also the direct measurement of what the protocol's selection discipline is for: nearly the whole
±0.03 band, available for free to anyone who picks the arm on the split they score it on.

### One unregistered observation, flagged as such

The measured half-width tracks the size of the **smaller class**, not of the cohort: 397 → 0.0021,
117 → 0.0196, 57 → 0.0167, 37 → 0.0297, 28 → 0.0308, 15 → 0.0556, monotone but for the 117/57
inversion. It is the expected direction and it was not registered, so it is recorded as an
observation and nothing is built on it. It does suggest that a single blanket band across cohorts
of 51 and 853 units was always the wrong shape of assumption, which is a criticism of the
inherited ±0.03 rather than of any number here.

### Where this is reported in the paper

The abstract's bound on the nulls, the paragraph that reads the three nulls against the band
("Where the shape carries the label, the encoding does nothing"), the rule paragraph's statement
that the ordering is robust, the DiaGraMo clause, and a Limitations paragraph carrying the
per-cohort widths and the no-tightening rule. The decision to report it in the paper rather than
only here was taken before the numbers were in, and is recorded above.

---

# Addendum H — the across-cohort layer (fixed 2026-11-25, before M1 was run)

Written before the run. None of the quantities this addendum declares had been computed when it was
written, and the script that computes them did not exist. What **was** already known is listed
below, in full, because this addendum is unusual in the study: the per-cohort margins it pools are
already published, so the direction of its moderator is not a blind prediction and must not be
presented as one. What is blind is whether a model that gives each cohort its own uncertainty, with
six cohorts, supports the ordering the paper's prose asserts.

## What forced this

Addendum F replaced the headline Δ with Δ_w, the margin against the bare trace **under the same
descriptor**, and the paper's claim became an ordering across cohorts: the encoding gains where the
task fixes the figure and nothing where the produced shape carries the label. That ordering is
currently argued in prose, cohort by cohort, against a blanket ±0.03 band. There is no estimate of
it. Six separate per-cohort analyses, each correct, do not constitute an analysis of the statement
that spans them, and the quantity the statement is about — how much the effect differs between
cohorts — has never been estimated. The study's statistics are per-cohort statistics repeated six
times.

Three consequences, none of them addressed anywhere in `runs/`:

1. **Multiplicity is controlled within cohorts and nowhere between them.** Each cohort's Holm family
   was declared in its own protocol. The six Δ_w contrasts are also a family, and that family has
   never been corrected.
2. **Every null in the study is reported without a power statement.** "Inside the band" and "could
   not have been detected" are different claims, and the study has only been making the first.
3. **Heterogeneity is the finding and it is the one thing not measured.** The paper's rule says the
   effect is not constant across cohorts. That is a statement about between-cohort variance, which
   is estimable.

## What is already known at the time of writing

From addendum F, confirmation splits, participant endpoint, all in `runs/*/f1_within_descriptor/`:

| cohort | n participants | Δ_w under LPQ | Δ_w under ResNet18 |
|---|---|---|---|
| ParkinsonHW, clean sub-cohort | 51 (15 / 36) | +0.086 | +0.014 |
| Zhu | 58 (30 / 28) | +0.109 | −0.014 |
| DiaGraMo, 14 slots | 273 (156 / 117) | −0.021 | −0.011 |
| Drotar–Dobeš | 120 (57 / 63) | +0.010 | −0.063 |
| PaHaW | 75 (38 / 37) | +0.002 | +0.011 |
| Character Trajectories | 853 recordings, one writer | +0.008 | +0.001 |

**Correction, same day, before M1 ran.** The *n* column above was first written from memory and
carried two wrong counts: Zhu as 29 and Drotar-Dobes as 115, against the 58 and 120 that
`tables/cohorts.tex` reports from the runs. The counts are corrected above and this note records
that they were wrong, rather than the table being quietly rewritten. **No threshold in this addendum
depends on n:** H10 and H11 are stated on tau-hat and I-squared, H12 on a coefficient of +0.05 and
on the extremity of one of 15 permutations, and the attainable p of 1/15 follows from there being
six cohorts, which was never in doubt. The counts enter the run only as the weights the bootstrap
variances already carry, and those are computed from the prediction files, not from this table.

Also known: the per-cohort 95 % intervals and Holm-adjusted *p* inside each cohort's own family; the
measured per-cohort split half-widths of addendum G (0.0021 to 0.0556, tracking the smaller class
rather than the cohort); and the floors of addendum D, including the two cohorts where the floor
exceeds every real arm.

**The admission this requires.** Because the six margins above are known, the moderator declared in
H12 is not a prediction made in ignorance. It is the paper's existing prose, restated as a model so
that it can fail. It can fail in three ways that the prose cannot: the pooled effect can be
indistinguishable from zero, the residual heterogeneity can survive the moderator, and the
permutation test can place the observed assignment where chance would put it. None of those three is
knowable from the table above.

## The estimands, declared

- **Primary: Δ_w under LPQ.** Per cohort, the participant-endpoint macro F1 of `lpq_selected` minus
  `lpq_static`, on the confirmation splits (master seed 20261219). LPQ is primary for a reason that
  predates any of these numbers and is documented in addenda C and E: it is the descriptor the whole
  screening-and-confirmation chain ran under, and the only one where the mechanism controls — the
  spatial shift, the within-stroke permutation, and the null-channel probe of H6 — locate the effect.
- **Secondary: Δ_w under the frozen ResNet18**, defined identically from `resnet18_selected` minus
  `resnet18_static`. Pooled and reported beside the primary, with its own heterogeneity, whatever it
  says.
- **Third, descriptive: Δ_φ**, each reported arm minus its cohort's floor (addendum D). Not pooled as
  an effect; used only for the pre-declared sensitivity analysis below.

**The six rows are fixed here.** One row per cohort, exactly the six of the headline table: PaHaW,
the clean ParkinsonHW sub-cohort, Zhu, DiaGraMo at 14 slots, Drotar–Dobeš, Character Trajectories.
The ParkinsonHW full release, the DiaGraMo writing and graphomotor slices and the DiaGraMo
three-way split do **not** enter as additional rows; they exist in `runs/` and admitting them would
let the family be chosen. SVC2004 has no participant endpoint and no floor and is excluded by
construction, as it already is in the paper.

## The run (M1)

`scripts/m1_across_cohorts.py`. Nothing is rendered, no feature is recomputed, no model is fitted,
and no split is drawn. The script reads only files that exist now:

- `runs/<cohort>/f1_within_descriptor/participant_predictions.csv` — and
  `runs/parkinsonhw/f1_within_descriptor_clean/` for the ParkinsonHW row — for the four arms per
  cohort, from which Δ_w and its bootstrap distribution are re-derived with the study's own
  machinery (`scripts/stats.py`: `prepare`, `stratified_weights`, `bootstrap_ci`, `paired_test`,
  `holm`), the same 10,000 label-stratified participant resamples and the seeds of §7.
- `runs/addendum_g_table.csv` — the 20-seed `seed_sd` per cohort and arm, for the sensitivity
  weighting and the variance components.
- `runs/<cohort>/d1_capture_floor/summary.csv` — the floors.

Outputs: `runs/across_cohorts/` with `pooled.csv`, `moderator.csv`, `power.csv`,
`variance_components.csv` and a `manifest.json` hashing every input, plus `tables/across.tex` in the
paper repository via `x3_paper_tables.py`.

## H10, registered with its direction

The six Δ_w under LPQ are **not one effect**: a random-effects pooling over the six cohorts, each
weighted by the inverse of its own participant-bootstrap variance, returns
**tau-hat ≥ 0.03 and I² ≥ 50 %**.

The 0.03 is the study's inherited band, used here as a reference magnitude and not as a claim about
any cohort: addendum G measured the real per-cohort widths and found them to run from 0.0021 to
0.0556, and those widths are reported in the same table so the reader can see what tau-hat is being
compared against.

## H11, the alternative, with equal standing

The six are **one effect plus noise**: **tau-hat < 0.03 and I² < 50 %**, in which case the
two-regime rule is not a property of the cohorts but a reading of six noisy numbers, and the honest
summary of the study is a single pooled margin with its interval.

The two are disjoint. Any other combination — tau-hat and I² on opposite sides — is declared
**ambiguous in advance** and is reported as neither, with both quantities printed.

## H12, the moderator, registered with its direction

The cohort-level moderator is binary and was coded in each cohort's own protocol before that
cohort's metrics existed: **the task fixes the figure** (ParkinsonHW clean, Zhu) against **the
produced shape carries the label** (PaHaW, Drotar–Dobeš, DiaGraMo, Character Trajectories). H12
holds when **both**:

- the moderator's coefficient in the meta-regression is **≥ +0.05**, and
- the observed assignment is the **most extreme of the 15** possible ways to place two of the six
  cohorts in the figure-fixed group, by the between-group difference in Δ_w, under a permutation
  that re-labels cohorts and leaves every cohort's estimate and variance untouched.

**The attainable floor on that p is declared now, before the run: 1/15 ≈ 0.067.** No permutation
test on this moderator can reach 0.05, so the word *significant* is not available for it at any
outcome, and the paper will not use it. The exact p is reported with its attainable minimum stated
beside it. This is a limit of having six cohorts, it was foreseeable, and it is foreseen here rather
than discovered in review.

## H13, the alternative to the moderator, with equal standing

The moderator **does not order the cohorts**: the coefficient is below +0.05, or the observed
assignment is not the most extreme of the 15. Then the across-cohort layer does not support the
rule, and the rule is demoted in the paper to what the mechanism controls can carry on their own —
the spatial controls, the null-channel probe of H6, and SVC2004 as the limiting case — with the
cohort ordering reported as the illustration it would then be, not as evidence.

## The pre-declared sensitivity analysis

The pooled primary is reported **twice**: over all six cohorts, and over the four that remain after
removing every cohort whose **Δ_φ ≤ 0**, that is, whose floor equals or exceeds its real arms. By
addendum D that removes Drotar–Dobeš and PaHaW, and the rule is written here, as a property of the
floor and not of the margins, before the pooled numbers exist. Both are reported whatever they say,
and neither is called the main result: a difference between them is itself the finding, because it
says how much of the pooled estimate rests on cohorts that two acquisition numbers can separate.

A second weighting is declared with equal standing and reported beside the first: inverse of the
**seed variance** measured on 20 fresh seeds in addendum G, where the bootstrap over participants
does not see split variation at all. Neither weighting is chosen after the fact.

## What is measured but not tested

Declared as measurements so they cannot become a family of tests chosen after the numbers. Each is
reported with its value, never with a verdict.

1. **Across-cohort multiplicity.** The six primary Δ_w contrasts are declared **one Holm family**
   here. The consequence is written before the arithmetic: if a contrast that survived inside its own
   cohort's family does not survive the six-cohort family, the paper says so in the Results, and the
   abstract's claim about that cohort is reduced to the surviving level. No contrast is moved to
   another family to save it.
2. **Minimum detectable effect, per cohort.** From each cohort's participant-bootstrap standard
   error of Δ_w, the two-sided 80 %-power MDE, `2.80 × SE`, reported beside n. Pre-declared reading:
   a cohort whose MDE exceeds the pooled estimate **could not have detected it**, so its null is
   uninformative rather than evidence of absence — including PaHaW, the cohort of the prior paper,
   where nothing survived multiplicity at 75 participants.
3. **Variance components.** The macro F1 variation decomposed into cohort, master seed and repeat,
   from the G1 seed runs. Pre-declared reading: if the seed component is of the same order as the
   pooled effect, then a single-split report of this kind of margin — the field's normal practice,
   and the prior paper's — cannot distinguish the two, and that is a statement about the literature
   rather than about any cohort here.
4. **The two-stage design, named.** Screening on master seed 20261119 and confirmation on 20261219,
   with the ±0.03 interim rule of §9 fixed before either ran, is a two-stage design with a
   pre-specified interim decision rule, and the paper's Methods will describe it as one. **No alpha
   propagation between the stages is claimed**: the two stages are treated as separate families, the
   confirmation stage's intervals are not adjusted for having passed a screen, and the selection
   inflation that screening can buy was measured separately in addendum G. Saying this plainly is
   the point; it is a description of what was done, not a new analysis.

## Stop rule, written before the results

This is the last analysis on this question. Whatever M1 returns, nothing is re-run to improve it: no
cohort is added or removed outside the pre-declared floor rule, no arm is re-picked, no moderator is
replaced, no third weighting is tried, and the ±0.03 reference is not retuned. If H11 holds, the
paper's rule becomes one pooled number and the regime story goes to the discussion as a conjecture.
If H13 holds, the rule rests on the mechanism controls alone. If the layer and the prose disagree,
the layer is reported and the prose is changed.

## Declared limitations, before the numbers

- **k = 6 is small for everything this addendum does.** tau-hat is poorly determined at six studies
  and the method-of-moments estimator is biased downward there, so the pooling uses **restricted
  maximum likelihood with the Hartung–Knapp adjustment** for the pooled interval, fixed here rather
  than chosen after seeing the spread. A meta-regression on one binary moderator with six points is
  at the edge of what is estimable, and is reported as descriptive.
- **The six cohorts are not exchangeable.** Two diseases, one developmental condition, one
  non-clinical corpus, four digitisers, and one cohort with a single writer. Exchangeability is the
  working assumption a random-effects model needs, and it is false here in any strict reading. The
  pooled number is therefore reported as a summary of six measurements made the same way, not as an
  estimate of the effect in a population of cohorts, and the prediction interval is reported with it
  precisely because it is wide.
- **Four of the six primary margins are already inside the measured split band**, so the pooling
  pools mostly noise on that side. This is not a defect to be corrected; it is the shape of the
  evidence, and the prediction interval is the honest expression of it.
- **One cohort is one writer.** Character Trajectories has no participant population, so its
  bootstrap variance is not comparable in kind to the others. It stays in the six because dropping
  it after the fact would be selection, and its weight and its incomparability are both printed.

## Addendum H — what M1 found (25 November 2026, after the run)

`scripts/m1_across_cohorts.py`, outputs in `runs/across_cohorts/`. Nothing was rendered, no feature
recomputed, no model fitted and no split drawn, as declared.

**The regression control first.** Every one of the twelve margins re-derived here reproduces the
margin its addendum F run archived, worst gap **0.000049**, which is inside the rounding of the
archive. The pooling below therefore operates on the same numbers the paper prints.

### H10 holds on the primary estimand, H11 on the secondary

Random effects over the six cohorts, REML, Hartung–Knapp interval, participant-bootstrap weights:

| set | k | pooled | 95 % CI | τ̂ | I² | Q (5 df) | prediction interval | verdict |
|---|---|---|---|---|---|---|---|---|
| LPQ, all six | 6 | **+0.0174** | −0.0287 to +0.0635 | **0.0307** | **65.1 %** | 14.33, p = 0.0137 | −0.078 to +0.113 | **H10** |
| LPQ, all six, seed weights | 6 | +0.0303 | −0.0240 to +0.0846 | 0.0482 | 89.4 % | 47.08, p < 0.0001 | −0.116 to +0.176 | **H10** |
| LPQ, above floor | 4 | +0.0345 | −0.0624 to +0.1315 | 0.0537 | 78.9 % | 14.25, p = 0.0026 | −0.231 to +0.300 | **H10** |
| LPQ, above floor, seed weights | 4 | +0.0432 | −0.0558 to +0.1423 | 0.0599 | 93.6 % | 46.97, p < 0.0001 | −0.247 to +0.334 | **H10** |
| ResNet18, all six | 6 | −0.0084 | −0.0327 to +0.0159 | 0.0139 | 47.8 % | 9.57, p = 0.0883 | −0.054 to +0.038 | **H11** |
| ResNet18, above floor | 4 | +0.0011 | −0.0010 to +0.0032 | **0.0000** | **0.0 %** | 1.57, p = 0.667 | −0.003 to +0.005 | **H11** |

H10 was registered as τ̂ ≥ 0.03 **and** I² ≥ 50 %; the primary returns 0.0307 and 65.1 %, on the
threshold for one and clear of it for the other, and the declared ambiguous band is not entered
under any of the four primary configurations. The secondary meets H11 on both counts in both
cohort sets, and above the floor it meets them exactly: **under the frozen backbone the six cohorts
are one effect, and that effect is +0.001 with an interval of ±0.002.** That is the first time the
study can say it as one quantity instead of six.

**Two things the layer says that the paper does not.** First, **the pooled primary margin does not
separate from zero** — under every declared weighting and both cohort sets, the interval contains
zero. Second, that is not a contradiction of the paper but a consequence of H10: pooling an effect
that exists in one regime and not the other produces a number that describes neither, which is what
τ̂ = 0.0307 against a pooled +0.0174 says. The pooled row is reported, and it is reported as the
wrong summary, with the moderator below as the right one. Both were declared before the run, and
neither is chosen now.

**The floor sensitivity moved the estimate up and the certainty down**, as the pre-declared rule
left open: dropping the two cohorts whose floor swallows their result (Drotár–Dobeš and PaHaW, by
Δ_φ ≤ 0 on the primary arm — exactly the two the addendum named) doubles the pooled margin to
+0.0345 and widens the interval past where it started. Four cohorts under Hartung–Knapp is a very
wide interval, which is the honest price of the exclusion rather than an argument against it.

### H12 holds: the moderator absorbs the heterogeneity

| quantity | value | registered threshold |
|---|---|---|
| coefficient, figure-fixed over shape-carries-label | **+0.0976** | ≥ +0.0500 |
| the same, unweighted between-group difference | +0.0981 | — |
| permutations at least as extreme | **1 of 15** | the observed must be the most extreme |
| exact p | **0.0667** | attainable minimum 0.0667 |
| residual τ̂ with the moderator | **0.0094** | — |
| τ̂ without it | 0.0307 | — |

Both statistics agree and both place the observed assignment first of fifteen. The moderator leaves
**τ̂ = 0.0094 of the 0.0307** it started with: nine per cent of the between-cohort variance
survives it. The rule the paper argues in prose is therefore supported when written as a model,
with a coefficient about the size of the two positive margins and almost nothing left over.

**And the p is 0.0667 because it cannot be smaller.** This is the limit declared before the run:
six cohorts, two in the figure-fixed group, fifteen assignments, so 1/15 is the floor. The word
*significant* is not available here at any outcome and the paper will not use it. What the test
establishes is that the observed split is the most extreme of every split available, which is the
strongest statement this design can make and is weaker than a p of 0.0667 looks.

### The six as one Holm family, and the pairing it exposes

| cohort | Δ_w | raw p | Holm, six-cohort family | Holm inside its own cohort family |
|---|---|---|---|---|
| Character Trajectories | +0.0075 | 0.0001 | **0.0006** | — |
| Zhu | +0.1090 | 0.0061 | **0.0305** | 0.018 |
| ParkinsonHW, clean | +0.0864 | 0.0647 | 0.2588 | 0.26 |
| DiaGraMo | −0.0212 | 0.1241 | 0.3723 | — |
| Drotár–Dobeš | +0.0103 | 0.5807 | 1.0000 | — |
| PaHaW | +0.0018 | 0.9854 | 1.0000 | — |

**No paper claim is retracted by the correction.** Zhu survives the larger family at 0.0305, and
ParkinsonHW fails it at 0.2588, which is what the paper already says about both. The pre-declared
consequence — reduce the abstract's claim to the surviving level — therefore costs nothing except
the honest replacement of one number: the paper's Holm *p* for Zhu becomes 0.0305, the value in the
family the study actually ran, rather than 0.018 from the family of its own cohort.

**One unregistered observation, and it is the one worth printing.** Character Trajectories is the
most significant contrast in the family, at Holm *p* = 0.0006, with a margin of **+0.0075** — an
order of magnitude below the band the study reads nulls against, and the cohort the paper describes
as the clearest null it has. ParkinsonHW is the reverse: **+0.0864**, eleven times larger, and it
fails the same family at 0.2588. Significance without magnitude and magnitude without significance,
in the same six-row family, separated by nothing but the number of units (853 against 51). It was
not registered and nothing is built on it, but it is the sharpest illustration in the study of why
the endpoint has to be an effect size with an interval, and it is recorded here for the Discussion.

### Power: five of six cohorts could not have detected the pooled effect

Minimum detectable effect at 80 % power, two-sided, from each cohort's own participant-bootstrap
standard error:

| cohort | units | Δ_w | SE | MDE at 80 % | could detect the pooled +0.0174 |
|---|---|---|---|---|---|
| ParkinsonHW, clean | 51 | +0.0864 | 0.0452 | **0.1266** | no |
| Zhu | 58 | +0.1090 | 0.0389 | 0.1089 | no |
| PaHaW | 75 | +0.0018 | 0.0237 | **0.0664** | no |
| Drotár–Dobeš | 120 | +0.0103 | 0.0187 | 0.0523 | no |
| DiaGraMo | 273 | −0.0212 | 0.0137 | 0.0384 | no |
| Character Trajectories | 853 | +0.0075 | 0.0020 | 0.0056 | yes |

The pre-declared reading applies to five of the six: their nulls are **uninformative about an
effect of the pooled size**, not evidence of its absence. Two readings follow that were not
registered and are flagged as such. The clean ParkinsonHW sub-cohort has an MDE of 0.1266 against
an observed margin of 0.0864, so it was underpowered **for its own effect** — which is why it
fails the family rather than anything having gone wrong. And Zhu's MDE of 0.1089 sits on its
observed 0.1090, so that cohort is at about 80 % power for the effect it reports: the one contrast
that survives is the one whose design could just carry it.

PaHaW, the cohort of the prior paper, could only have detected a margin of **+0.066 or larger**.
Nothing in the VISAPP short paper's analysis was wrong; its cohort could not answer the question it
asked. That is the quantitative form of a sentence that paper had to write qualitatively.

### Variance components: the split noise is the size of the cohort signal

Primary margin on 600 draws — six cohorts × twenty fresh master seeds × five repeats:

| component | SD | levels |
|---|---|---|
| cohort | **0.0372** | 6 |
| master seed within cohort | **0.0179** | 120 |
| repeat within seed | 0.0369 | 600 |
| total | 0.0533 | 600 |
| range of the six cohort means | 0.0833 | 6 |

A reported margin averages five repeats, so the noise on one reported number is the seed component,
**0.0179**, against a between-cohort signal of **0.0372**: the split is worth about half of what
the cohort is worth. The pre-declared reading stands — a single-split report of a margin this size
cannot distinguish the two, which is a statement about the normal practice of this literature,
including the prior paper's, and not about any cohort here.

The second declared weighting is built from these: per-cohort seed SDs of 0.0286 (ParkinsonHW
clean), 0.0228 (PaHaW), 0.0169 (Zhu), 0.0154 (DiaGraMo), 0.0121 (Drotár–Dobeš) and 0.0014
(Character Trajectories). They are smaller than the bootstrap SEs on four cohorts and larger on
none by much, and the pooled estimate under them is +0.0303 rather than +0.0174 — the same verdict
under a different notion of uncertainty.

**One declared absence.** The seed weighting exists for the primary descriptor only. Addendum G ran
the four competitive arms, which do not include `resnet18_static`, so there is no seed-level view of
the secondary margin. It is reported as missing rather than substituted, and the secondary's pooled
row carries bootstrap weights only.

### What the stop rule requires, applied

Nothing is re-run. No cohort was added or removed outside the pre-declared floor rule, no arm
re-picked, no moderator replaced, no third weighting tried, and the ±0.03 reference was not
retuned. H10 and H12 both hold, so neither of the demotion branches fires: the rule stays as the
paper's claim, now with an estimate, a residual heterogeneity and a permutation test behind it
instead of six paragraphs.

### Disclosure added by the 25 November review, after the run

The review of the same day re-derived this addendum by an independent path and found one thing the
run had not reported: on the configuration the paper presents --- LPQ, all six, bootstrap weights
--- REML returns tau-hat = 0.0307 and so clears the registered threshold of 0.03 **by 0.0007**,
while DerSimonian-Laird on the same six estimates returns 0.0208, which would fall in the band this
addendum declared ambiguous. REML was fixed here before the run and for the stated reason that the
method-of-moments estimator is biased downward at six studies, so the verdict stands as declared;
what was missing was the disclosure.

`pool()` now returns the DerSimonian-Laird tau-hat and a second verdict beside the declared one, the
paper prints both as columns, and the text says which part of the result does not depend on the
choice: I-squared and Q are computed from fixed-effect weights and are the same under either
estimator. Of the four LPQ configurations, two clear 0.03 under either. H11 is unaffected --- under
the backbone the two estimators agree to 0.0002, and both give exactly zero above the floor.

**This is not a breach of the stop rule.** The rule forbids running something new to recover an
unfavourable number. Reporting a second variance estimator can only weaken a verdict, never rescue
one, and here it weakens two. Nothing was rendered, refitted or re-split: re-running M1 returned
every other output byte for byte identical.

### Where this is reported in the paper

Four places, and the decision is recorded here before the prose is written. The pooled primary and
its heterogeneity, with the moderator beside it, go in Results as the across-cohort statement the
paper currently makes six times. The six-cohort Holm family replaces the within-cohort *p* for Zhu.
The MDE column joins the per-cohort table of the layer itself rather than the cohorts table, which
is a change from the sentence first written here: it belongs beside the margin it bounds, and
printing it twice would be worse. The significance-without-magnitude pairing is stated in Results,
where the table is, and the Discussion draws the general reading from it rather than repeating the
numbers. Both deviations are reporting decisions taken after the numbers were in, which is why they
are recorded here instead of being made silently. The variance components go to the Limitations paragraph that already carries addendum
G's widths. The significance-without-magnitude pairing goes to the Discussion, flagged as the
unregistered observation it is.

---

# Addendum I — the task-level layer (fixed 2026-11-28, before M2 was run)

Written before the run. No per-task quantity on the confirmation splits had been computed when
this was written, and `scripts/m2_task_level.py` did not exist. As in addendum H, what **was**
already known is listed in full, because this layer re-slices prediction files whose
participant-level aggregates are already published, and one of the six cohorts has had its tasks
looked at before.

## What forces this

Addendum H estimated the statement that spans the cohorts and hit a wall that is arithmetic, not
statistical: with six cohorts and two of them on one side of the declared moderator, the exact
permutation test has a smallest attainable *p* of **1/15 ≈ 0,067**. That ceiling was declared
before M1 ran and it held — the observed assignment was the most extreme of the fifteen and the
*p* was 0,067, the minimum. No amount of signal can do better at six units. The paper therefore
cannot make its central claim with a test, only with an estimate and an interval.

The claim, however, is about a **task property**, and the task is a unit this study already has.
Three things change when the unit becomes the task:

1. **The confound separates.** A contrast between cohorts moves the instrument, the population and
   the task together. Within a cohort the device and the participants are fixed by construction, so
   a task contrast isolates the property the hypothesis names. Two cohorts contain both kinds of
   task, which makes a within-cohort test possible.
2. **The fusion rule disappears.** Each participant contributes at most one recording per task
   slot, so a per-slot endpoint is a per-participant endpoint restricted to that slot. The majority
   vote over a participant's tasks — which mixes slots of unequal difficulty, and which addendum G
   showed carries much of the split noise — is not used at all.
3. **The units multiply.** Thirty slots over six cohorts, fifteen on each side of the moderator,
   with the restricted permutation of H14 below reaching 8.008 distinct assignments instead of
   fifteen.

And one thing this layer adds that no layer of this study has: **the hypothesis that two arms are
equivalent, stated as a hypothesis rather than read off a null result.** Every "inside the ±0,03
band" sentence in `RESULTS.md` is an absence of evidence presented as evidence of absence. With a
margin fixed in advance and two one-sided tests it becomes a claim that can fail.

## What is already known at the time of writing

From addendum F and addendum H, confirmation splits, participant endpoint, **pooled over all of a
cohort's tasks**: the six Δ_w under LPQ (+0,086 ParkinsonHW clean; +0,109 Zhu; −0,021 DiaGraMo;
+0,010 Drotár–Dobeš; +0,002 PaHaW; +0,008 Character Trajectories), the six under the backbone, the
pooled estimate (+0,017, I² = 65 %), the moderator coefficient (+0,098, *p* = 0,067), the
per-cohort floors of addendum D and the split widths of addendum G.

Three disclosures, because they bound what this layer can claim:

1. **DiaGraMo's two task sets have already been compared, and the comparison failed.** Addendum B
   declared H1/H2 with direction over the `graphomotor` and `writing` slices and both failed: the
   margin was +0,030 on the graphomotor side and +0,069 on the writing side, the reverse of the
   prediction. That is ten of the thirty slots on one side and four on the other, already read at
   the slice level. **H14 below is therefore predicted to fail by the evidence already in hand**,
   and is declared anyway, because the slice comparison was two aggregates while this is thirty
   estimates with intervals, and because PaHaW's internal contrast has never been formed.
2. **PaHaW's tasks are not blind.** The prior paper reports its participant endpoint over T2–T4
   rather than over all eight slots, so a restriction of that cohort's tasks was chosen in earlier
   work. PaHaW enters as eight rows and is additionally **removed in a pre-declared sensitivity
   analysis** (I-sens), and no verdict may rest on the version that keeps it if the two disagree.
3. **Per-task macro F1 exists on the screening splits.** Every `e1_encodings` run archived
   `per_task_macro_f1.csv` for all eighteen variants. Those are screening-split numbers for the
   encoding sweep. This layer uses the **confirmation** splits (master seed 20261219) and the four
   within-descriptor arms of addendum F, whose per-task breakdown has never been computed or read.

## The estimand, declared

- **Primary: Δ_w(s), per slot, under LPQ.** For slot *s*, the macro F1 of `lpq_selected` minus the
  macro F1 of `lpq_static`, both evaluated on the recordings of slot *s* only, on the confirmation
  splits, with the participant as the resampling unit. The arm is the cohort's selected
  representation: **no per-slot selection is performed**, because selecting inside a slot would
  widen the family and change the estimand.
- **Secondary: Δ_w(s) under the frozen ResNet18**, defined identically.
- **Third, descriptive:** each slot's margin against its cohort's capture floor. The floor is a
  cohort-level quantity and is **not** re-estimated per slot; it is carried as a cohort attribute,
  and that is a limitation, not a measurement.

Uncertainty is the study's own: 10.000 label-stratified participant bootstrap resamples
(seed 20261120), participant-wise swap randomisation (seed 20261121), all repeats of a participant
moving together. The standard error of a slot is the standard deviation of those replicates.

## The thirty rows are fixed here

| cohort | slots | figure imposed | shape informative |
|---|---|---|---|
| PaHaW | 8 | T1, the spiral | T2–T8, letters, words, sentence |
| ParkinsonHW, clean sub-cohort | 2 | both spirals | — |
| Zhu | 2 | spiral, wave | — |
| DiaGraMo | 14 | slots 4–13 | slots 1, 2, 3, 14 |
| Drotár–Dobeš | 1 | — | the one unsegmented recording |
| Character Trajectories | 3 | — | the three declared pairs |

Fifteen on each side. The assignment follows the rule each cohort's protocol already states and is
fixed here, before any per-slot number exists. The ParkinsonHW row is the clean sub-cohort, as in
addendum H. SVC2004 has no participant endpoint and is excluded by construction. The DiaGraMo
three-way split, the ParkinsonHW full release and the Character Trajectories 20-class addendum are
**not** admitted as extra rows.

A slot with fewer than twenty participants in its confirmation predictions is reported and excluded
from every pooled quantity. On the counts in `runs/` the smallest slot has 47, so the rule is not
expected to fire; it is declared so that it cannot be invented later.

## The equivalence margin, and the three outcomes

**δ = 0,03 macro F1.** Not chosen here: it is the band this project has used since the PaHaW work
to mean "within split noise", and addendum G measured the split-to-split half-widths that justify
it (0,0021 to 0,0556 per cohort, tracking the smaller class). It is declared as a single value for
all thirty slots, because a per-slot margin derived from that slot's own noise would make the
threshold depend on the data.

Two one-sided tests at α = 0,05, which is the 90 % interval of Δ_w(s):

- **superior** — the lower bound of the 90 % interval exceeds +δ;
- **equivalent** — the whole 90 % interval lies inside (−δ, +δ);
- **inferior** — the upper bound is below −δ;
- **inconclusive** — none of the above.

"Inconclusive" is a power statement and is reported as one, never as equivalence. The minimum
detectable effect at 80 % power is printed for every slot beside its verdict.

## H14, the moderator, registered with its direction

> **H14.** Within a cohort, Δ_w(s) is larger on figure-imposed slots than on shape-informative
> slots. Supported if **both**: the coefficient of the binary property in the two-level model is
> **≥ +0,05**, and the **restricted within-cohort permutation** *p* is **≤ 0,05**.

The permutation holds each cohort's number of imposed slots fixed and permutes the labelling only
inside cohorts, so the statistic cannot be driven by differences between cohorts. Only PaHaW
(1 of 8) and DiaGraMo (10 of 14) vary under it, giving C(8,1) × C(14,10) = 8 × 1.001 = **8.008**
distinct assignments, enumerated exactly. The smallest attainable *p* is 1/8.008 ≈ 0,00012.

The unrestricted permutation over all thirty slots is computed and reported **beside** it, never
substituted: it ignores the clustering and answers a different question.

## H15, the alternative, with equal standing

> **H15.** The coefficient is below +0,05, or the restricted permutation *p* exceeds 0,05. The task
> property does not explain slot-level margins once the cohort is held fixed.

Given disclosure 1 above, **H15 is the outcome this addendum expects.** If it holds, the paper's
ordering is a between-cohort ordering and must be stated as one: the encoding's advantage tracks
something that differs between these corpora — instrument, population, task, or all three — and the
task property alone does not carry it. That is a demotion of the paper's central claim and it is
accepted here, before the numbers, as the price of asking.

## H16, equivalence, registered with its direction

> **H16.** At least **8 of the 15** shape-informative slots are declared *equivalent* at δ = 0,03.

This is the hypothesis that the encoding is not merely unhelpful where the shape carries the label,
but *demonstrably as good as* the bare trace there — a positive claim, which no null result in this
study has ever supported.

## H17, the alternative, with equal standing

> **H17.** Fewer than 8 are equivalent. The corpora do not have the precision to support an
> equivalence claim at this margin, and the study's "inside the band" sentences were power
> statements all along.

## I-sens — the sensitivity analyses, pre-declared

Three, each reported beside the primary and never in place of it:

1. **Without PaHaW** (22 slots), because its tasks are not blind (disclosure 2).
2. **Without the slots of any cohort whose capture floor exceeds its best real arm** — on the
   values in `runs/` that is Drotár–Dobeš, floor 0,929, so 29 slots. Declared by the rule, not by
   the cohort's name.
3. **Under the backbone** instead of LPQ, the secondary estimand, with its own pooling.

If a verdict on H14 or H16 changes sign between the primary and any sensitivity analysis, the
verdict is reported as **not established**, in those words.

## What is measured but not tested

Declared so that none of it can be promoted to a test after the fact: the two variance components
of Δ_w(s) (between cohorts, and between slots within a cohort); I² at slot level; the Holm family
of the thirty superiority tests; each slot's minimum detectable effect; the prediction interval of
the slot-level pooled estimate; and the per-slot margin over the cohort floor.

## Stop rule, written before the results

`scripts/m2_task_level.py` renders nothing, fits nothing, re-splits nothing and re-picks no arm.
It reads `runs/<cohort>/f1_within_descriptor/task_predictions.csv.gz` — the clean sub-cohort
directory for ParkinsonHW — and nothing else that is not already in `runs/`. The regression control
is that **the participant-level Δ_w re-derived from these same files must reproduce the value
addendum F archived** for every cohort, to four decimal places; a divergence is a bug in the
re-analysis and is printed as one.

Not permitted after seeing any number here: adding or removing a slot, re-assigning the moderator,
changing δ, switching the primary descriptor, introducing a per-slot selection, or replacing the
restricted permutation with the unrestricted one.

## Declared limitations, before the numbers

- Thirty slots are not thirty independent units. Fourteen come from one cohort and eight from
  another, so the two-level model is doing most of the work and its between-slot component is
  estimated mainly inside DiaGraMo.
- Drotár–Dobeš contributes one slot because its recordings carry no task boundaries, so the second
  dysgraphia cohort cannot inform the within-cohort contrast at all.
- The floor is a cohort attribute here. A per-slot floor is possible and is not computed; it is
  named in future work rather than attempted inside this layer.
- Character Trajectories has one writer, so its three slots carry no participant-level claim. They
  enter as recording-level slots and the asymmetry is reported.
- The moderator's direction is informed by this study's own corpus-level results, as addendum H
  already disclosed. What is blind here is the within-cohort version of it.

## Addendum I — what M2 found (28 November 2026, after the run)

`scripts/m2_task_level.py`, outputs in `runs/task_level/`. The regression control passed in all
twelve cohort-by-descriptor cells: the participant-level Δ_w re-derived from the task prediction
files reproduces the value addendum F archived, worst gap 5 × 10⁻⁵. Nothing was rendered, fitted,
re-split or re-picked.

### Both registered hypotheses of this layer failed

**H14 failed; H15 holds, in both of its conditions and with the sign reversed.** The within-cohort
coefficient of the task property is **−0,0090** against the declared threshold of +0,05, and
**3.128 of the 8.008** enumerated assignments are at least as extreme as the observed one, exact
*p* = **0,391** against an attainable minimum of 0,00012. The unrestricted permutation, declared as
contrast only, gives −0,0103 with *p* = 0,158 of 100.000 draws. Once the cohort is held fixed,
whether the task imposes the figure does not account for the slot-level margins. This is the second
instrument the study has pointed at that question and the second no, after H1/H2 on DiaGraMo — and
the addendum declared in advance that this was the expected outcome.

**H16 failed; H17 holds.** Four of the fifteen shape-informative slots are declared equivalent at
δ = 0,03, against the declared threshold of eight. Eleven are inconclusive. The three that carry it
are the Character Trajectories pairs, whose standard errors are an order of magnitude below any
clinical slot's, plus the DiaGraMo copy slot. The equivalence claim is **not supported**, and the
reason is precision: **26 of the 30 slots have an MDE₈₀ above the margin itself**.

The consequence for the demotion branch H15 declares: the paper's ordering must be stated as a
between-cohort ordering, not as a task mechanism. It is.

### The slot-level picture

Two slots are superior: the ParkinsonHW static spiral, +0,152 with 90 % interval
[+0,070, +0,236], and the Zhu spiral, +0,119 with [+0,042, +0,200]. Their companion slots are
+0,007 and +0,060. Six slots are equivalent, twenty-two inconclusive, none inferior. Three DiaGraMo
slots have intervals entirely below zero without reaching −0,03 (big spiral −0,033, saw −0,028,
rainbow −0,043).

Pooled over the thirty slots: **+0,000**, 95 % [−0,008, +0,009], τ̂ = 0,0118, I² = 53 %. Neither
pre-declared sensitivity set moves it (−0,000 without PaHaW over 22 slots; +0,000 without
Drotár–Dobeš over 29), so no verdict is "not established". Under the backbone the thirty slots are
one effect of +0,000 with τ̂ = 0.

### The multiplicity pairing, which is the sharpest thing here

Five of the thirty randomisation *p* are below 0,05 uncorrected. **After Holm over the thirty,
exactly one survives, and it is the smallest of the five**: the `m`/`n` character pair, +0,020,
adjusted *p* = 0,003 — a margin inside the equivalence band. The two superior slots do not survive:
ParkinsonHW static spiral adjusted *p* = 0,123, Zhu spiral 0,549. The largest effects in the study
are the least certain and the only certain one is too small to matter. The superiority verdicts of
the TOST procedure read an interval and are uncorrected by construction; that is stated in the
paper rather than papered over.

### The variance components, measured and not tested

Between slots of one cohort **τ̂ = 0,0098**; between cohorts **τ̂ = 0,0067**; median sampling SD of
a single slot **0,0164**. **Task-to-task variation inside a cohort exceeds cohort-to-cohort
variation**, and both are below the noise of a single slot. The τ̂ = 0,031 and I² = 65 % that
addendum H attributed to differences between cohorts do not survive being asked at which level they
live.

The two sides of the moderator differ in dispersion rather than in mean: imposed slots −0,001 with
τ̂ = 0,0212 and I² = 65 %, informative slots +0,005 with τ̂ = 0,0055 and I² = 17 %. Imposing the
figure looks like a necessary and nowhere near sufficient condition for a large margin. **This is
not a test and is flagged as an unregistered reading**, carried to the discussion as a hypothesis
for another study.

### Two unregistered observations, flagged as such

1. **Pooling slots weights a cohort by how many tasks it administered.** DiaGraMo contributes
   fourteen units and Drotár–Dobeš one, so the slot-level +0,000 and the cohort-level +0,017 are
   two estimands, not two estimates of one quantity. The addendum did not declare this and the
   paper says so where it reports both.
2. **A design number falls out of the MDE column.** Scaling each slot's standard error by the usual
   inverse square root, resolving 0,03 at 80 % power would take a median of **480 participants per
   task** across the twenty-seven clinical slots, range 256 to 1.187; seventeen of the twenty-seven
   would need more than twice what they have. The largest clinical cohort here has 273. Not
   registered, arithmetic rather than inference, and it is the item the paper's future work leads
   with.

### What the stop rule requires, applied

Nothing was re-run. No slot was added or removed, the moderator was not re-assigned, δ was not
changed, the primary descriptor was not switched, no per-slot selection was introduced and the
restricted permutation was not replaced by the unrestricted one. Both of this layer's registered
hypotheses failed and both are reported as failures.

### Where this is reported in the paper

The reframed draft `main-transfer.tex` in the paper repository. The thirty slots are
`tables/tasklevel.tex` and the pooled layer with the moderator is `tables/taskpooled.tex`, both
emitted by `scripts/x3_paper_tables.py` like every other table. Section 3.8 of the paper
("The task as the unit") reports the numbers without inference; section 4 states the plan and
applies it, including the ledger of the nine directional hypotheses this study has registered —
three held, six did not.

---

# Addendum J — the modern frozen backbone (fixed 2026-11-30, before anything was run)

Written before the run, and **registered without running**: no embedding of any image under any
backbone other than the ResNet18 of addendum F has been computed, and `scripts/m3_frozen_backbone.py`
does not exist. As in addenda H and I, everything already known is listed in full, because this
layer re-descriptors images that are already on disk and the comparison descriptor is already run
and published.

## What forces this

A reviewer of this paper will ask one question in one line: *your conclusion is that the corpora
lack the precision to resolve the effect — how do you know the limit is not your descriptor?*
Today the honest answer is "our second descriptor is a frozen ResNet18 trained on ImageNet in
2015", and that is a weak answer in 2026. The question deserves a registered arm rather than a
paragraph of reassurance.

It deserves one for a second reason, which is the mechanism rather than the rhetoric. $\Delta_w$ is
*selected minus static under the same descriptor*, so when the inner selection stops choosing a
minimap the margin is zero by construction rather than by measurement. Under the frozen backbone
the pooled margin over the thirty slots is $+0{,}00000006$ with a 95 % interval of
$[-0{,}0001, +0{,}0001]$ — an interval that tight is not a strong null, it is a sign that the two
arms are often the same arm. Whether a stronger representation makes the encoding redundant, and
how often, is measurable, and nothing in this study has measured it.

## What this addendum does not do

It adds no participant, draws no new partition and cannot resolve the margin of $0{,}03$ at slot
level. The power statement of addendum I stands untouched: twenty-six of thirty slots cannot
resolve the declared margin, and a median of 480 participants per task would be needed. **This
layer answers whether the representation is the binding constraint, and nothing else.** No claim
about transfer, equivalence or the acquisition floor changes because of it.

## What is already known at the time of writing

Confirmation splits, master seed 20261219, participant endpoint, pooled over a cohort's tasks
(addenda F and H):

| cohort | LPQ static | LPQ $\Delta_w$ | backbone static | backbone $\Delta_w$ | floor margin of the best real arm |
|---|---|---|---|---|---|
| ParkinsonHW, clean | 0,757 | +0,086 | 0,911 | +0,014 | +0,259 |
| Zhu et al. | 0,627 | +0,109 | 0,893 | −0,014 | +0,406 |
| DiaGraMo | 0,658 | −0,021 | 0,720 | −0,011 | +0,263 |
| Drotár–Dobeš | 0,767 | +0,010 | 0,825 | −0,063 | **−0,146** |
| PaHaW | 0,634 | +0,002 | 0,619 | +0,011 | +0,008 |
| Character Trajectories | 0,982 | +0,008 | 0,995 | +0,001 | +0,497 |

Pooled over the six (addendum H): LPQ $+0{,}017$ $[-0{,}029, +0{,}063]$, $I^2 = 65$ %; backbone
$-0{,}008$ $[-0{,}033, +0{,}016]$. Over the four above their floor: LPQ $+0{,}035$, backbone
$+0{,}001$. Pooled over the thirty slots (addendum I): LPQ $+0{,}000$ $[-0{,}008, +0{,}009]$,
$\hat\tau = 0{,}0118$, $I^2 = 53$ %; backbone $+0{,}00000006$ $[-0{,}0001, +0{,}0001]$.

So the backbone static score already exceeds the LPQ static score in **five of the six** cohorts,
PaHaW being the exception, and the backbone margin is at or below zero in four of six. The
directions declared below are read off this, and that is stated plainly in the disclosure.

## The arm, fixed here so it cannot be shopped afterwards

Exactly one backbone, named now, with no search of any kind permitted afterwards:

| decision | value, fixed |
|---|---|
| model | DINOv2 ViT-B/14, `facebook/dinov2-base`, the published weights, no fine-tuning |
| representation | the final-layer CLS token, 768 dimensions |
| no layer search | intermediate layers will not be tried, nor concatenations of layers |
| no resolution search | images resized to 224×224, bicubic, from the renderer's existing square canvas |
| normalisation | the mean and standard deviation the model card specifies |
| head | the same logistic head, the same $C$ grid and the same nested CV as the ResNet18 arm |
| images | **the images already on disk.** Nothing is re-rendered, no renderer parameter changes |
| splits | the existing confirmation splits. No new partition is drawn, so this is not a second look |
| cohorts | the same six, the same thirty slots, ParkinsonHW on its clean sub-cohort |

If the weights cannot be obtained, this addendum is **withdrawn in writing** rather than satisfied
with a different model.

## H18, the mechanism, registered with its direction

**The inner selection chooses a minimap less often under the stronger representation.** Measured as
the proportion of outer training folds in which the selected encoding is any minimap rather than
the bare trace, per cohort, under DINOv2 against the same proportion under LPQ.

*Declared direction: down.* H18 holds if the proportion falls in **at least five of the six**
cohorts. It fails at four or fewer, and a rise in four or more is evidence against the reading that
a strong representation makes the colour channel redundant.

## H19, the descriptor is not the limit, registered with its direction

**A modern representation raises the bare trace, not the margin.** The DINOv2 static score against
the LPQ static score, participant endpoint, per cohort.

*Declared direction: up.* H19 holds if the DINOv2 static score exceeds the LPQ static score in **at
least five of the six** cohorts, matching what the 2015 backbone already achieves. It fails at four
or fewer, which would mean the frozen ResNet18 was not a weak descriptor after all and the
reviewer's question has a different answer from the one we expect.

## H20, the floor guard, registered with its direction

**A stronger descriptor does not lift the corpora off their acquisition floor.** The margin of the
best real arm over the two-number floor of addendum D, recomputed with DINOv2 among the real arms.

*Declared direction: unchanged.* H20 holds if Drotár–Dobeš's best real arm remains **below** its
floor and PaHaW's margin over its floor remains inside $\pm 0{,}03$. It fails if either cohort
clears its floor by more than $0{,}03$ — which would be good news and would have to be reported as
a failure of this hypothesis, because it is registered in the direction we expect, not in the
direction we would prefer.

## H21, equivalence of the pooled margin to zero, registered as expected

Pooled $\Delta_w$ over the thirty slots under DINOv2, 90 % interval, against the standing margin
$\delta = 0{,}03$ and the four outcomes of addendum I.

*Declared direction: equivalent to zero.* **This one is close to guaranteed and is registered for
completeness, not as evidence.** The ResNet18 arm already returns $+0{,}00000006$ with an interval
four orders of magnitude inside the margin, for the structural reason given above: when the
selector picks the static arm, the two arms coincide. H21 is reported, and no argument in the paper
will rest on it. Superiority here would refute it and would be a genuine surprise.

## J-sens — the sensitivity analyses, pre-declared

1. **Without PaHaW**, whose tasks are not blind to us, as in every layer of this study.
2. **Mean-pooled patch tokens** instead of the CLS token, reported beside the primary and **never
   substituted for it**. This is the one pooling variant allowed, declared now precisely so that it
   cannot be discovered later.
3. **Restricted to the fifteen figure-imposed slots**, where the encoding is supposed to work.

## What is measured but not tested

The per-slot DINOv2 scores and intervals, the embedding runtime, the selection proportions per
cohort beyond the five-of-six count, and the rank correlation between the LPQ and DINOv2 slot
margins. These go in the tables and are read as description. No hypothesis rests on them and no
threshold is declared for them.

## Stop rule, written before the results

One backbone, one embedding pass, one run. No second model, no layer sweep, no resolution sweep, no
fine-tuning, no re-rendering, no new partition. If H18, H19 or H20 fail, they are reported as
failures in the hypothesis ledger beside the six that already failed. The paper gains one table and
one paragraph in the statistical section, and no claim beyond what is declared here. If a result
here contradicts a published number of addenda F, H or I, the regression is a defect of this layer
and the earlier number stands until the defect is found.

## Declared limitations, before the numbers

The comparison is between **descriptors**, not between representations in general: a frozen
embedding with a linear head is not what a well-resourced group would do with 2026 methods, and we
say so rather than implying that nothing better exists. Fine-tuning any model of this scale on
cohorts of 51 to 853 units is not a measurement at this sample size, which is why it is excluded by
the stop rule rather than merely skipped. H18's proportion is read off a selection that happens
inside outer training folds, so it is a property of the pipeline as declared and not of the
encoding in the abstract. And the direction of every hypothesis here comes from our own published
ResNet18 arm, so none of them is a blind prediction; they are registered so that the expected
outcome cannot be rewritten after the fact, which is a weaker claim than discovery and is stated as
such.

## Disclosure, before the run

Three things were known when this was written and are declared rather than left for a reader to
find: the backbone static score already beats LPQ in five of six cohorts, so **H19 is the expected
outcome**; the pooled backbone margin over the thirty slots is already zero to four decimal places,
so **H21 is close to structural**; and Drotár–Dobeš is already below its floor and PaHaW already at
it, so **H20 is the expected outcome** as well. The only hypothesis here whose outcome we cannot
largely anticipate is **H18**, the selection proportion, which has never been computed under any
descriptor. A reader is entitled to weigh the four accordingly, and the paper will say so in the
same words.

## Correction J-1 — the resampler is bilinear, not bicubic (written 2026-11-30, before the run)

The table above fixes "images resized to 224x224, **bicubic**". This pipeline does not resample
that way: `lpq.preprocess` crops the foreground, pads to a square and resizes with **BILINEAR**,
and it is the same resampling the ResNet18 arm has used since the PaHaW work. The word "bicubic"
in the draft describes the DINOv2 model card, not this pipeline, and it was a drafting slip.

It is corrected towards the pipeline rather than towards the card, for the reason that gives the
whole addendum its meaning: what is being compared are **descriptors**, and the comparison is only
clean if both arms receive exactly the same image. Changing the interpolator would put a difference
into the comparison that is not the descriptor.

Bicubic is **not run**, not even as a sensitivity, so that it cannot be chosen afterwards. It is
declared here, dated, before `scripts/m3_frozen_backbone.py` exists, and the run manifest records
the resampler that was actually used.

## Correction J-2 — H18 was not measurable with the registered machinery (written 2026-11-30, before the run)

H18 was declared as "the proportion of outer training folds in which the selected encoding is any
minimap **rather than the bare trace**". Writing the script showed that this proportion does not
exist in this pipeline: in `h5_competitive.arm_inputs` the candidate set of a `*_selected` arm is
the dynamic encodings **only**, so the inner selector can never choose the bare trace. The declared
proportion is one hundred per cent by construction, under any descriptor, and H18 as written cannot
fail. A hypothesis that cannot fail is not a hypothesis.

It is corrected by opening the candidate set, not by changing any existing arm. Two arms are added,
**`lpq_open`** and **`dinov2_open`**, identical to `lpq_selected` and `dinov2_selected` except that
the static trace enters as one more candidate. H18 is measured on them:

> the proportion of the twenty-five outer folds whose `selected_representation` is **not** `static`,
> per cohort, under DINOv2 against the same proportion under LPQ.

*Declared direction, unchanged: down.* H18 holds if the proportion falls in **at least five of the
six** cohorts. It fails at four or fewer.

The `*_selected` and `*_static` arms of addenda F and J are **untouched**, so no published number
moves and $\Delta_w$ remains what it was. `lpq_open` and `dinov2_open` exist for H18 alone: they
enter no other hypothesis, no pooled estimate over the thirty slots and no comparison with the
acquisition floor. It is declared here, before the run, that `lpq_open` adds an LPQ run the stop
rule of addendum J did not foresee. That is the price of making the one hypothesis of that addendum
whose outcome we cannot anticipate measurable at all, and it belongs in the protocol rather than in
a table afterwards.

# Addendum K — the exploratory deep-learning phase (fixed 2026-11-30, before K1 was run)

## What this is, and what it is not

Every layer of this document until now is confirmatory: a question, a direction, a threshold, one
run. This addendum is the opposite and says so in its first line. It is an **exploratory** phase
whose purpose is to find out whether a 2026 training recipe does better than the frozen descriptors
this study has used, on images and recordings that already exist. Nothing found here is evidence
for any claim in the manuscript.

It is registered in advance for exactly one reason: so that a result found by searching cannot
later be presented as if it had been predicted. The register is the protection, not the plan.

## The partition rule, which is the whole protection

Every run of this addendum uses the **screening** splits, master seed 20261119.

The confirmation splits of master seed 20261219 are **not read, not loaded and not touched** by any
script of this addendum. A script of this layer that opens `splits/confirmation.json` is a defect
of the layer, to be fixed and re-run, not a result. The confirmation splits are the one thing this
project cannot buy back once spent, and an exploratory phase is precisely where they would be spent
without anyone noticing.

If something found here is worth claiming, it goes to the confirmation splits **once**, under an arm
named in a further addendum written before that run. That is the only route from here into the
paper.

## What may be searched here, and what may not

Free, and expected to be searched: architecture, depth, input representation, number of input
channels, optimiser, learning-rate schedule, number of epochs, augmentation, pretraining corpus,
loss, class balancing, ensembling, test-time augmentation.

Not free, because these are what make a number comparable to the rest of the study:

1. **The participant is the unit.** All recordings of a participant stay in one fold.
2. **Normalisation stays within the recording**, percentiles 5/95, no statistic from the set and no
   label in the renderer.
3. **Task fusion is the majority vote** over a participant's available tasks, ties to the positive
   class, fixed before fitting.
4. **The endpoint is macro F1 at the participant level**, with the recording-level value reported
   beside it.
5. **The six cohorts and the thirty slots** are the ones already declared; ParkinsonHW is its clean
   sub-cohort.
6. **The equivalence margin stays 0.03** and is not re-derived from anything measured here.

## K1 — the fine-tuning baseline, so that K2 and K3 mean something

Fine-tune an ImageNet-initialised ResNet18 end to end on the rendered images, on the screening
splits, selecting epochs and learning rate inside the training folds only. Two inputs: the bare
trace, and the minimap chosen by the same inner selection the frozen arms use.

This is the arm the addendum J limitations section says a well-resourced group would reach for, and
which that addendum's stop rule excluded. K1 exists because without it neither K2 nor K3 can be told
apart from "any training at all beats a frozen descriptor".

## K2 — the channel bottleneck, which is the one new idea here

The nine encodings of this study exist because LPQ wants three channels and ImageNet wants three
channels. A convolutional network does not. K2 feeds **one ink plane plus one plane per available
signal** — two planes for Zhu, five for PaHaW — with the first convolution re-initialised for that
number of channels and the rest of the network from ImageNet.

If the colour triple was ever a bottleneck rather than a representation, this is where it shows.
Declared comparison: K2 against K1 on the bare trace, same folds, same recipe otherwise.

## K3 — within-domain pretraining, using the corpora that are not endpoints

The study holds large corpora whose participant labels are not clinical: SVC2004 (1,600
signatures, no participant endpoint at all), Character Trajectories (2,858 characters, one writer)
and DiaGraMo's non-target tasks. K3 pretrains on those with a self-supervised or
writer-identification objective, then fine-tunes on each clinical cohort.

This is transfer inside the data format, which is the question the paper asks, approached from the
training side instead of the descriptor side.

## What is recorded for every run of this addendum

The seed, the split name, the architecture, every hyperparameter actually used, the epoch chosen,
the wall-clock time, the GPU, and the aggregate metrics. Per-participant predictions stay out of
any public repository, as rule 8 of the project requires. A run whose configuration was not
recorded did not happen.

## When something here is worth taking to confirmation

A pre-declared bar, so that the decision is not made by looking at the biggest number:

> an improvement of at least **+0.05** participant macro F1 over the K1 bare-trace baseline, in at
> least **two** cohorts, reproduced on a **second, fresh set of exploratory seeds** — not the
> confirmation splits — with the same configuration and no further search.

The bar is +0.05 and not +0.03 because +0.03 is the split noise this project measured in addendum G,
and an exploratory phase searches over enough configurations that the best of them will clear the
noise by chance.

## Stop rule, written before the first run

This phase closes at the end of the night of 2026-11-30 to 2026-12-01. What has run by then is what
there is. If nothing clears the bar above, that is the result, and the paper says that a fine-tuned
modern recipe did not clear a declared bar on these corpora — which is a stronger sentence than
silence, and is the sentence this addendum most expects to write.

No arm of this addendum enters the manuscript's tables of record, the pooled estimates, the
hypothesis ledger or the acquisition-floor comparison without a further addendum and a confirmation
run.

## Declared limitation, before the numbers

Fine-tuning a network of any modern size on cohorts of 51 to 853 participants is not a measurement
at this sample size; addendum J said so and excluded it, and nothing here makes it untrue. What K
can establish is an upper bound on what training buys on data of this size, and an upper bound is
worth having precisely because the paper's conclusion is about precision rather than about method.

## K-note 1 — the training design of K1 and K2, fixed before the first fit (2026-11-30)

Two decisions that the addendum left open and that must not be made while looking at a metric.

**Tasks are pooled, not fitted separately.** The frozen arms of this study fit one classifier per
task inside each outer fold. A network cannot be fitted that way at this budget — the grid alone
would be thousands of trainings — and pooling is in any case the better use of a few hundred
images. So K1 and K2 fit **one network per outer fold** over all of a participant's tasks at once,
and the participant decision is still the majority vote over that participant's recordings, as the
addendum requires. This makes K1 and K2 comparable to each other and **not** directly comparable to
the frozen per-task arms; the write-up says so wherever a number of one sits beside a number of the
other.

**One recipe, no hyperparameter search.** Declared here in full, and not tuned afterwards:

| decision | value, fixed |
|---|---|
| initialisation | torchvision ResNet18, `IMAGENET1K_V1`, the same checkpoint digest the frozen arm pins |
| head | a single logistic output, replacing `fc` |
| input | 224x224, the renderer's images through `lpq.preprocess`, ImageNet mean and standard deviation |
| optimiser | AdamW, learning rate 3e-4, weight decay 1e-4 |
| schedule | cosine to zero over 20 epochs, no warm restart |
| batch | 32, or the training set when it is smaller |
| loss | binary cross-entropy with the positive class weighted by the training class ratio |
| augmentation | horizontal flip off; rotation +-7 degrees, translation +-5 %, scale 0.95-1.05, all on the training split only |
| early stop | the epoch with the best macro F1 on an inner validation split of 20 % of the **training participants**, drawn with the fold's own seed |
| seeds | `SELECTION_SEED` plus the fold index, as every other layer of this study |

The learning rate and the epoch count are the defaults a practitioner would reach for; they were
not chosen by trying alternatives on these data. If a later run searches them, that search is a new
note in this addendum, written before it runs.

## K-note 2 — what the K2 planes conflate, declared before K2 ran (2026-11-30)

Checked on Zhu and PaHaW before the arm ran: the planes come out in register, every signal plane
lies inside the ink support, and the ink plane peaks at 224 rather than 255 because a thin line
survives two resamplings as grey.

That last fact has a consequence worth stating. Plane *i* is `ink x signal_i`, so an antialiased
pixel carrying a high signal and a dense pixel carrying a low one arrive at the network as the same
number. The two are **conflated by construction**, and the alternative — a signal plane that
ignores ink density, with density carried only by plane 0 — is a different arm, not a correction.

It is not changed here. K2 was registered with this definition before anything ran, and swapping it
now because a check made the consequence visible is exactly the untracked choice this protocol
exists to prevent. If the conflation turns out to matter, the clean plane becomes **K2b**, declared
in its own note, and the two are reported side by side.

## K-closure — the phase is closed, the bar was not met (written 2026-11-30, after the last run)

The stop rule of this addendum is invoked. Twelve runs completed on the night of 2026-11-30: K1
(`k1_static`) and K2 (`k2_stack`) on all six cohorts, screening splits, master seed 20261119. The
confirmation splits of master seed 20261219 were not read by any script of this layer; the guard in
`scripts/k1_finetune.py` and the tests in `tests/test_addendum_k_guard.py` are the record of that.

Participant macro F1, with the frozen arms on the same splits as context:

| cohort | K1 bare trace | K2 stack | K2 - K1 | LPQ static | DINOv2 static |
|---|---|---|---|---|---|
| parkinsonhw_clean | 0.8647 | 0.8772 | +0.0125 | 0.7238 | 0.947 |
| zhu | 0.8827 | 0.8754 | -0.0073 | 0.6828 | 0.959 |
| diagramo | 0.6932 | 0.6849 | -0.0083 | 0.6635 | 0.742 |
| drotar | 0.7688 | 0.7964 | +0.0276 | 0.7783 | 0.776 |
| pahaw | 0.5453 | 0.5171 | -0.0282 | 0.6038 | 0.640 |
| chartraj | 0.9910 | 0.9927 | +0.0017 | 0.9833 | 0.996 |

**The declared bar — +0.05 in at least two cohorts, reproduced on fresh exploratory seeds — was
cleared in zero cohorts.** The largest K2 gain over K1 is +0.0276, inside the +-0.03 split noise of
addendum G, which is why the bar was set at +0.05 before any run. The second set of exploratory
seeds was therefore not run: it exists to re-test a candidate, and there is no candidate.

Consequently, and by this addendum's own terms: no K arm enters the tables of record, the pooled
estimates over the thirty slots, the hypothesis ledger or the acquisition-floor comparison. No K
arm goes to the confirmation splits. The confirmation partition is spent exactly as much as it was
before this phase began, which is the outcome the partition rule was written to secure.

**K3 was not run.** It is declared above and has no runner; under the stop rule, what ran by the
end of the night is what there is. K3 remains available to a future addendum, which would be
written before it runs, like every other.

What the manuscript may say from this phase, in the exploratory register and nowhere else:

> A fine-tuned ImageNet ResNet18, in a single fixed recipe with no hyperparameter search, did not
> clear a pre-declared margin of 0.05 participant macro F1 over its own bare-trace baseline in any
> of the six cohorts, and fell below the frozen DINOv2 descriptor in five of the six. Feeding one
> plane per dynamic signal in place of a three-channel colour encoding moved participant macro F1
> by at most 0.03, in both directions across cohorts.

Both sentences are bounded by the limitation declared before the numbers: at 51 to 853
participants, this is an upper bound on what training buys on data of this size, not a measurement
of what a well-resourced effort could reach.

# Addendum L — cross-corpus transfer inside the data format (fixed 2026-11-30, before L1 was run)

## Why there is another exploratory addendum

Addendum J answered the reviewer who says the acquisition floor is an artefact of a weak
descriptor: a 2024 self-supervised backbone lifts the bare trace in all six cohorts and none of
them clears its floor. Addendum K answered the reviewer who says nobody trained anything: a
fine-tuned recipe did not clear a declared bar and fell below the frozen descriptor in five of six.

One objection is left, and it is the strongest of the three, because it is the objection this
paper's own title invites: **the corpora were never used together.** Every arm so far fits one
cohort at a time, on 51 to 853 participants. A reviewer will ask whether pooling six corpora of
dynamic handwriting — which is exactly the transfer the paper is about — buys what one corpus
cannot. This addendum measures that instead of answering it in prose.

Exploratory, in the same register as K. Nothing found here is evidence for any claim in the
manuscript, and the only route into the paper is a confirmation run under an arm named in a later
addendum. Registered before the first run so that a searched result cannot be presented as a
predicted one.

## The partition rule, unchanged

Screening splits, master seed 20261119, through the same `guard` that addendum K installed and
`tests/test_addendum_k_guard.py` covers. No script of this addendum opens
`splits/confirmation.json`.

## The pool, and the leakage rule that defines it

For each held-out cohort, the pretraining pool is **the other cohorts that carry an impairment
endpoint**: PaHaW, ParkinsonHW (clean sub-cohort), Zhu, Drotar-Dobes, DiaGraMo, minus the held-out
one.

Two corpora that addendum K named as pretraining material are **excluded as sources**, and the
change is declared here rather than taken silently:

- **Character Trajectories** carries character identity, not impairment. Pooling it into an
  impaired-versus-control target would be a label that means nothing. It stays a **target**, with a
  pool of all five impairment cohorts.
- **SVC2004** carries genuine versus forgery, which is not impairment either. Addendum K named it
  for a *self-supervised* objective; L1 is supervised, so it is out. A self-supervised arm on
  SVC2004 remains possible and would be its own note.

The leakage rule, which is the whole validity of the arm:

1. **No participant of the held-out cohort enters its pool.** Subject identifiers collide across
   corpora, so the pool namespaces them as cohort plus identifier, and the runner asserts that the
   held-out cohort contributes zero rows. An assertion, not a comment.
2. **One checkpoint per held-out cohort**, shared by all twenty-five of its outer folds. This is
   sound precisely because no participant and no fold of the target cohort was involved in making
   it; it is not a per-fold quantity, and pretending otherwise would cost six times the compute for
   no change in what is measured.
3. The pool uses **every recording** of each source cohort, including rows that are test rows under
   that cohort's own partition. Admissible here, and stated: the held-out cohort's evaluation never
   involves those participants, and no source cohort's own published result is read from this arm.

## L1 — zero-shot transfer, which is the new number

The checkpoint applied to the held-out cohort **with no fine-tuning and no calibration**, decision
at logit above zero, majority fusion over tasks as everywhere else.

Primary: participant macro F1. Declared now, before the run, and reported beside it: **ROC AUC on
the participant-level score.** The reason is stated in advance — macro F1 at an uncalibrated
threshold can collapse from prior shift alone, so the threshold-free number is what says whether
the *ordering* carries anything across corpora. Reporting only the one that looks better afterwards
is the move this protocol exists to prevent.

**No bar. L1 is descriptive**, filed as measured and not tested, in the same way as the rank
correlation of addendum J.

## L2 — pretrain, then fine-tune

The K1 recipe and the K1 screening folds exactly, static RGB input, initialised from the L1
checkpoint instead of from ImageNet. Nothing else changes, so the difference is the initialisation.

Declared comparisons: against **K1** (same input, same folds, ImageNet initialisation), and against
the cohort's **acquisition floor** — the floor `m1_across_cohorts.ROWS` names, so the number is the
one the paper prints, including ParkinsonHW's clean sub-cohort floor from `c2_clean_confirmation`
rather than the full release.

## L3 — the clean signal plane, which K-note 2 anticipated as K2b

Plane *i* is the signal **without** the ink-density multiplication, with density carried by plane 0
alone; everything else is K2, including the conv1 rule and the ImageNet initialisation. K-note 2
declared this arm before K2 ran and declined to substitute it; here it is run beside K2 rather than
in place of it.

L3 runs **only if L1 and L2 have finished**. It is declared now so that it cannot be chosen after
L2's numbers are known.

## The recipe, fixed, not searched

Pretraining: AdamW, learning rate 3e-4, weight decay 1e-4, batch 32, 20 epochs, cosine to zero,
BCEWithLogits with the pool's own positive weight, the K-note 1 augmentation unchanged. Early stop
on recording macro F1 over a held-in 20 per cent of the pool's participants, stratified by cohort
and label; the checkpoint is the best such epoch. Fine-tuning: K-note 1 verbatim.

These are the defaults a practitioner reaches for, not values chosen by trying alternatives on
these data. A later search is a new note, written before it runs.

## The bar, and the second trigger

For L2, the bar of addendum K, unchanged: **+0.05 participant macro F1 over K1 in at least two
cohorts, reproduced on a fresh set of exploratory seeds.** It is +0.05 and not +0.03 because +0.03
is the split noise addendum G measured.

A second, independent trigger: **any cohort crossing its acquisition floor where it did not
before.** In the wording addendum J's H20 already uses, that would be reported as a failure of the
floor guard and as the most interesting result of this project — not as a success of the method.
A floor that can be cleared is a finding about the floor.

## Stop rule, written before the first run

This phase closes at 08:00 on 2026-12-01. What has run by then is what there is. No arm of this
addendum enters the tables of record, the pooled estimates, the hypothesis ledger or the
acquisition-floor comparison without a further addendum and a confirmation run.

## Declared expectation, and the limitation, both before the numbers

Expected: zero-shot transfer close to chance, and L2 within split noise of K1. The reason to spend a
night on an expected negative is that the alternative is a paragraph of reassurance, and a reviewer
can tell the difference.

The limitation, which a negative result does not escape: pooling an impairment label across
Parkinson's disease, dysgraphia and handwriting difficulty treats three conditions as one target.
That is deliberate — the question is whether impaired handwriting has any corpus-independent
signature at all — but it means a negative L1 does **not** separate "no transferable signature"
from "three incompatible endpoints pooled into one". Both readings stay open, and the arm is
reported with both.

## L-note 1 — what the clean plane does off the ink, declared before L3 ran (2026-11-30)

L3 was declared above as "the signal without the ink-density multiplication, with density carried
by plane 0 alone". Writing the assembly showed that this sentence does not fully determine the
plane, and the undetermined part is not small.

The single-signal renderer paints the signal into the red channel **of ink pixels only** and leaves
blank paper white, so red is 255 off the trace. K2's plane *i* is `ink * red_i`, which happens to
zero the background as a side effect of the multiplication. Remove the multiplication as written
and the background becomes 255 — **maximum signal everywhere there is no ink**, which is a worse
defect than the density conflation L3 exists to remove.

L3's plane *i* is therefore the signal **masked to the ink support**: `red_i` where ink is non-zero,
and zero elsewhere. Density is carried by plane 0 alone, which is what K-note 2 asked for, and
blank paper carries no signal, which K-note 2 did not say but plainly meant.

This is a decision, not a mechanical consequence, so it is written here before L3 runs rather than
explained afterwards. It is checked rather than asserted in prose:
`tests/test_addendum_l_pool.py::test_the_clean_plane_is_the_signal_itself_masked_to_the_ink`
reads a real Zhu render and requires plane 0 to be identical to K2's, the signal planes to be zero
off the support, and on the support to be at or above K2's `ink * signal` and strictly above it
somewhere — the last clause because two arms that produce the same array are one arm.

## Addendum L closed, and the exploratory phase with it (2026-12-01, 00:58)

The stop rule of addendum L set 08:00 on 2026-12-01 and said that what had run by then was what
there was. All three arms finished at 00:58, seven hours inside the rule, on all six targets. The
phase is therefore closed complete rather than truncated, and nothing below is a partial reading.

| cohort | floor | K1 static | K2 stack | L1 zero-shot | L1 AUC | L2 pretrained | L3 clean | L2−K1 | L3−K2 |
|---|---|---|---|---|---|---|---|---|---|
| zhu | 0.4727 | 0.8827 | 0.8754 | 0.5695 | 0.8071 | 0.8064 | 0.8723 | −0.0763 | −0.0031 |
| drotar | 0.9292 | 0.7688 | 0.7964 | 0.3220 | 0.6118 | 0.7602 | 0.8155 | −0.0086 | +0.0191 |
| parkinsonhw_clean | 0.6655 | 0.8647 | 0.8772 | 0.5149 | 0.6630 | 0.8768 | 0.8605 | +0.0121 | −0.0167 |
| chartraj | 0.5012 | 0.9910 | 0.9927 | 0.4071 | 0.4556 | 0.9920 | 0.9906 | +0.0010 | −0.0021 |
| pahaw | 0.6424 | 0.5453 | 0.5171 | 0.3304 | 0.5853 | 0.5393 | 0.5630 | −0.0060 | +0.0459 |
| diagramo | 0.4528 | 0.6932 | 0.6849 | 0.3636 | 0.6650 | 0.6799 | 0.6974 | −0.0133 | +0.0125 |

### L1 — filed as measured, which is what "descriptive" obliged

L1 carried no bar, and the two numbers were declared together before the run precisely so that the
flattering one could not be chosen afterwards. Both are now on the record.

Macro F1 at the uncalibrated threshold is **below the acquisition floor in all six cohorts**, and in
drotar, pahaw and diagramo the confidence interval has zero width — one class predicted for every
participant. The companion AUC is the reason that declaration was made: between 0.585 and 0.807 in
the five impairment targets, so **the ordering does carry something across corpora even where the
decision rule collapses from prior shift alone**. The two numbers disagree, and the protocol's only
defence against reporting whichever suits the argument was to name both in advance; it held.

Zhu's 0.8071 is the largest, and the reading written when it was the only cohort in hand — that it
was "a real finding" — does not survive the other five. It is the best of six, it is not reproduced
by any other target, and the per-cohort spread is wide enough that the maximum of six draws is not
evidence of a transferable signature.

Character Trajectories gives the one number below chance: **AUC 0.4556**. Its label is character
identity, which is why addendum L excluded it as a *source* while keeping it a target. Transfer into
it ran slightly the wrong way, which is the exclusion confirmed by measurement rather than by
argument.

### L2 — the bar, cleared in zero cohorts

The declared bar was +0.05 participant macro F1 over K1 in at least two cohorts. **Cleared in zero.**
Five of the six differences sit inside the ±0.03 split noise that addendum G measured; the one that
leaves it leaves it downwards, −0.0763 on Zhu, where initialising from five pooled corpora is
actively worse than initialising from ImageNet. No fresh-seed reproduction was run, because the bar
was not met on the first set and the stop rule made reproduction conditional on meeting it.

### L3 — and a gap in the addendum, declared as a gap

Addendum L declared L3's input, its eligibility condition and, in L-note 1, its treatment off the ink
support. It **did not declare a bar for L3.** That is an omission in the addendum, not a licence to
pick one now, so it is recorded as one.

Read under the only form this project has used, the K bar applied to L3's own comparator (+0.05 over
K2 in at least two cohorts), L3 clears in **zero**: the maximum is +0.0459 on PaHaW, a single cohort
and under the threshold. That reading is stated here as a reading. The honest summary is narrower and
does not depend on it: removing the ink-density multiplication moves the stack by between −0.017 and
+0.046, which is the span of split noise, and it moves no cohort across its floor.

PaHaW's +0.0459 is the one number in addendum L that a fresh-seed run could have been about. It is
not run, and it is left unrun rather than run now, because a +0.046 picked out as the maximum of six
after the fact is the search this protocol exists to prevent. An addendum that wants it must declare
it as a hypothesis before it runs.

### The second trigger — not fired

No cohort crosses its acquisition floor where it did not before. PaHaW's best L arm is 0.5630 against
a floor of 0.6424; Drotar-Dobes's is 0.8155 against 0.9292. The floor guard is not breached, so the
result that addendum L named in advance as "this project's most interesting result" did not occur,
and the floor stands.

### What enters the manuscript, and what does not

No arm of addendum L enters the tables of record, the pooled estimates, the hypothesis ledger or the
acquisition-floor comparison. Nothing from this addendum touched `splits/confirmation.json`; the
guard that addendum K installed held for every run, and `tests/test_addendum_k_guard.py` still passes.

The manuscript may take these two sentences, bounded as written:

> Pooling the five impairment corpora into a single pretraining set and transferring to a held-out
> cohort did not lift any cohort above its acquisition floor: zero-shot transfer fell below the floor
> in all six targets, and pretraining before fine-tuning changed participant macro F1 by between
> −0.076 and +0.012, within the split-to-split variation of the protocol.

> Participant-level ROC AUC between 0.59 and 0.81 in the five impairment targets indicates that some
> cross-corpus ordering survives even where an uncalibrated decision rule does not, so the negative
> result bounds the usefulness of naive pooling rather than denying a transferable signature.

The limitation declared before the run applies to both and must travel with them: pooling an
impairment endpoint across Parkinson's disease, dysgraphia and handwriting difficulty treats three
conditions as one target. A negative L1 does not separate "no transferable signature" from "three
incompatible endpoints pooled into one", and the manuscript may not present it as the first.

### The exploratory phase closes here

Three addenda, three reviewer objections, answered by measurement:

- **J** — the floor is an artefact of a weak descriptor. A 2024 self-supervised backbone lifts the
  bare trace in all six cohorts and none clears its floor. ρ = −0.19 between LPQ and DINOv2 slot
  margins: the per-slot margin is a property of the task–descriptor pair, not of the task.
- **K** — nobody trained anything. A fine-tuned recipe missed a pre-declared bar in all six cohorts
  and fell below the frozen descriptor in five.
- **L** — the corpora were never used together. Pooling five corpora lifts no cohort above its floor,
  and on the cohort with the most headroom it is worse than ImageNet.

Each was registered before it ran, each had a bar fixed in advance, and no bar was met. The
acquisition floor is not a limitation of the descriptor, of the training, or of the amount of data;
it is a property of these corpora. That is the paper's claim, and the exploratory phase was the
attempt to break it. No further exploratory arm runs without a new dated addendum.

---

# Addendum M — the decomposition on twenty seeds instead of one (fixed 2026-12-01, before M1 or M2 was run)

Written before either run and before the quantity of M1 was extracted. What already exists, and
what each half of this addendum does and does not add, is set out below so that the declaration
cannot be read as fitted to an answer.

## Why there is a confirmatory addendum after the exploratory phase closed

The closure of addendum L ended the exploratory phase: three reviewer objections answered, three
bars missed, the acquisition floor left standing. Nothing in that phase touched the paper's positive
claim, and this addendum is about that claim rather than about the floor.

The paper's one positive statement about the encoding is the **within-descriptor margin under LPQ**:
addendum F measured +0.086 on the clean ParkinsonHW sub-cohort and +0.109 on Zhu, both above the
±0.03 split noise addendum G measured, and the abstract states that range rather than the
across-descriptor Δ. The paper's central *negative* statement about the encoding is addendum F's H9:
the within-backbone margin is inside ±0.03, so most of Δ is a change of descriptor rather than of
painted channel.

**Both rest on a single draw of the confirmation partition.** This project's own rule is that no
gain counts without repetition under fresh seeds (project rules, rule 3), and the rule has been
applied to the exploratory arms and not yet to the two numbers the manuscript leans on. That is the
asymmetry this addendum removes.

## What already exists, stated before anything is read

Addendum G built **twenty fresh master seeds**, 20270101 to 20270120, for every cohort, and ran four
arms under each: `lpq_static`, `lpq_selected`, `kinematic83`, `resnet18_selected`. Those runs are in
`runs/<cohort>/g1_split_noise/<seed>/` and for the clean sub-cohort in
`runs/parkinsonhw/g1_split_noise_clean/<seed>/`.

Two consequences, both checked in the code before this was written:

1. **Δ_w under LPQ is already computed on twenty fresh seeds in every cohort**, because both arms it
   needs were in addendum G's arm list. It has never been read out. `g2_split_noise_report.py`
   reduces each cohort to its own *reported* arm minus `lpq_static`, and for four of its seven rows
   that reported arm is `resnet18_selected` — an across-descriptor Δ, not the within-LPQ margin. The
   per-seed `summary.csv` files hold the quantity; no script has ever taken it.
2. **Δ_w under the backbone is not available on any fresh seed**, because `resnet18_static` was not
   among addendum G's four arms. It exists on the confirmation partition alone, from addendum F.

## M1 — a declared reading, not an experiment

M1 extracts `lpq_selected − lpq_static` per cohort per seed from the runs named above and reports
its mean, standard deviation and 5th–95th percentile across the twenty seeds, beside addendum F's
single confirmation-partition value.

**This is pre-registration of an analysis, not of an experiment, and the difference is stated rather
than blurred.** The runs pre-exist and could in principle have been inspected before this was
written; they were not, and the only guarantee offered is the commit order — this addendum is
committed before the extraction script is written. A reader who declines that guarantee should treat
M1 as exploratory, and the manuscript will not cite M1 as a pre-registered test.

## M2 — the run, which is what the compute buys

M2 adds **one arm, `resnet18_static`**, to the twenty seed partitions addendum G already built, in
every cohort, through `h5_competitive.run` and the clean sub-cohort's own evaluator, exactly as
addendum F ran it on the confirmation partition.

Nothing is rendered, no feature is extracted, no descriptor is introduced and no partition is built:
`V0_static_resnet18` exists for every cohort from `h4_baseline_features.py`, and the seed files
exist from addendum G. The only new thing is the pairing of an existing arm with existing
partitions.

**Addendum F's stop rule is not engaged, and the reading is declared here rather than argued later.**
That stop rule forbids a new encoding, a new geometry, a new backbone or a re-rendering to rescue
the number. M2 introduces none of the four. It cannot rescue anything either: adding seeds to an arm
can only confirm an interval or widen it, and the direction that would favour the method — a
within-backbone margin above +0.03 — is declared below as an outcome that forces the manuscript's
decomposition to be **re-reported**, not as a win.

No run of this addendum opens `splits/confirmation.json`. The guard addendum K installed applies
unchanged, and `tests/test_addendum_k_guard.py` covers it.

## Order of execution, fixed so that truncation cannot be selective

**Seed-major.** Seed 20270101 across all six cohorts and the clean sub-cohort, then 20270102, and so
on in ascending order. At any moment the run is stopped, every cohort has the same number of
completed seeds, so a truncated M2 is balanced by construction rather than by choice.

**Minimum for a reading: five seeds.** Below that, no M2 number is reported at all, for any cohort.
The number of completed seeds is printed in the result table and travels with any figure quoted from
it.

## H22, the within-LPQ margin under fresh seeds, with its direction

If the paper's positive claim is a property of these cohorts rather than of one partition, then over
the completed seeds the **mean Δ_w(LPQ) stays above +0.03 on the clean ParkinsonHW sub-cohort and on
Zhu**, and stays inside ±0.03 on Drotár–Dobeš, PaHaW, DiaGraMo and Character Trajectories.

## H23, the alternative to H22, with equal standing

The mean Δ_w(LPQ) falls inside ±0.03 on either decisive cohort. Then addendum F's +0.086 or +0.109
is a single-draw result, the abstract may not state it as the encoding effect, and the manuscript
reports the seed interval in its place.

A third outcome is named in advance so that it cannot be presented as a discovery: **a null cohort
rising above +0.03.** That would mean the per-cohort reading of Δ_w is seed-sensitive in both
directions, and it is reported as weakening every per-cohort Δ_w statement in the paper, including
the two favourable ones — not as a new positive result on that cohort.

## H24, the within-backbone margin under fresh seeds, which is F1's H9 with twenty draws

If addendum F's H9 holds as a property of the cohorts, then over the completed seeds the **mean
Δ_w(ResNet18) is inside ±0.03 in all six cohorts**, as its single confirmation draw was (+0.014,
−0.014, −0.011, −0.063, +0.011, +0.001).

## H25, the alternative to H24

On at least one cohort the mean Δ_w(ResNet18) is **above +0.03**. Then F1's single draw understated
the encoding effect under the backbone, H9 does not hold as stated for that cohort, and the
manuscript's decomposition is re-reported with the seed interval and with H9 restricted to the
cohorts where it survives. This outcome is more favourable to the method than the published one and
is declared with the same standing as H24, before the run, for exactly that reason.

The band between ±0.03 and the thresholds named is declared ambiguous in advance; a result there is
reported as neither.

## What is reported, whichever way it comes out

A single table, `runs/addendum_m_table.csv`, with one row per cohort: the completed seed count, and
for each of Δ_w(LPQ) and Δ_w(ResNet18) the seed mean, standard deviation, 5th and 95th percentile,
and addendum F's confirmation-partition value beside them. The paper quotes the seed interval, not
the point, for any per-cohort margin it states.

## Stop rule, written before the first run

M2 closes at **08:00 on 2026-12-01**. What has completed by then is what there is, read under the
five-seed minimum above. No arm, cohort, seed or comparison is added to this addendum after a number
from it has been seen; an extension is a new dated addendum.

## Declared limitation

Twenty seeds of the same design over the same participants bound **split sensitivity**, not
generalisation. A margin that survives twenty partitions of ParkinsonHW is still a margin measured
on those participants, with that cohort's acquisition channel, under that task set. Nothing in this
addendum speaks to transfer, which addendum L measured and found absent, and nothing in it raises
any cohort above its acquisition floor, which no addendum of this project has done.

## Addendum M — what M1 and M2 found (2026-12-01, 02:56)

Both halves are complete: twenty of twenty seeds, all six cohorts and the clean sub-cohort, finished
at 02:56, five hours inside the stop rule. The five-seed minimum never bound and no result below is
a truncated reading.

**The pairing is sound in fact, not by assumption.** M2 ran `lpq_static` beside its new arm for the
sole purpose of checking that its runs and addendum G's are comparable. Across **140 cohort–seed
pairs the two runs agree on `lpq_static` to exactly zero** — not to a tolerance, to the bit. Every
Δ_w(ResNet18) below is therefore a within-partition comparison of two arms, one from each run, and
the construction that makes M2 cheap is also the construction that could have invalidated it.

| cohort | Δ_w(LPQ) 20 seeds | p05–p95 | F1 draw | Δ_w(R18) 20 seeds | p05–p95 | F1 draw |
|---|---|---|---|---|---|---|
| ParkinsonHW clean | **+0.0722** | +0.028 … +0.119 | +0.086 | **+0.0111** | −0.010 … +0.038 | +0.014 |
| Zhu | **+0.0704** | +0.052 … +0.092 | +0.109 | **−0.0042** | −0.028 … +0.018 | −0.014 |
| Drotár–Dobeš | +0.0318 | +0.016 … +0.049 | +0.010 | **−0.0423** | −0.071 … −0.020 | −0.063 |
| PaHaW | −0.0057 | −0.037 … +0.022 | +0.002 | **+0.0349** | +0.002 … +0.081 | +0.011 |
| DiaGraMo | −0.0111 | −0.044 … +0.005 | −0.021 | −0.0051 | −0.030 … +0.019 | −0.011 |
| Character Trajectories | +0.0060 | +0.004 … +0.009 | +0.008 | +0.0010 | +0.000 … +0.002 | +0.001 |
| ParkinsonHW, full release | +0.1074 | +0.064 … +0.175 | — | −0.0022 | −0.019 … +0.017 | — |

### H22 holds: the paper's positive claim survives twenty partitions

The within-LPQ margin stays above +0.03 on both decisive cohorts — **+0.0722** on the clean
ParkinsonHW sub-cohort and **+0.0704** on Zhu — and inside ±0.03 on PaHaW, DiaGraMo and Character
Trajectories. The one statement this paper makes in favour of the encoding is not an artefact of one
partition.

Two things must travel with it, and the second was declared before the numbers.

**The published values sit above the seed mean, and Zhu's sits outside its own seed interval.**
Zhu's confirmation draw of +0.109 is above the 95th percentile of the twenty seeds (+0.092); the
clean sub-cohort's +0.086 is inside its interval but above its mean of +0.072. The confirmation
partition was kind to both cohorts. **The manuscript quotes the seed interval, not the point**, for
every per-cohort within-descriptor margin, and the honest central values are +0.072 and +0.070 — not
+0.086 and +0.109.

**Drotár–Dobeš, a declared null, rose to +0.0318.** H23 named this outcome in advance and fixed its
reading: it is reported as weakening every per-cohort Δ_w statement in the paper, the two favourable
ones included, and **not** as a new positive result on that cohort. Nothing clinical follows from it
in any case — Drotár–Dobeš's capture floor is 0.9292, above every arm in the study.

### H24 is refused and H25 holds, in both directions, on cohorts below their floors

H24 required the within-backbone margin inside ±0.03 in all six cohorts, as its single draw was. Over
twenty seeds **two cohorts leave the band, in opposite directions**:

- **PaHaW, +0.0349.** Twelve of twenty seeds above +0.03, none below −0.03, and the 5th percentile is
  +0.0017 — the margin is positive under every one of the twenty partitions. The single confirmation
  draw said +0.011, so **F1 understated the encoding effect under the backbone on PaHaW**, and H9
  does not hold as stated for that cohort. This is H25, declared before the run with the same
  standing as H24 precisely because it favours the method.
- **Drotár–Dobeš, −0.0423.** Sixteen of twenty below −0.03, none above +0.03, 95th percentile
  −0.0196 — negative under every partition. Painting the channel costs under the backbone on that
  cohort, consistently, which H24 also excludes and which no hypothesis of this addendum predicted
  in that direction.

**Neither becomes a claim about handwriting, and the reason is the floor.** Every arm reported for
PaHaW sits at or below its acquisition floor of 0.6424 (`lpq_selected` 0.6362, `resnet18_selected`
0.6300), and every arm for Drotár–Dobeš sits far below its floor of 0.9292. A margin of +0.035
between two arms that are both below the floor measures a difference between two things that do not
beat the recording channel. It is reported as a decomposition result and not as a result about
Parkinson's disease.

### H9 is confirmed where it was claimed, with twenty draws instead of one

The two cohorts addendum F declared decisive are the two the decomposition was about, and on both
the within-backbone margin stays inside the band over twenty seeds: **+0.0111** on the clean
ParkinsonHW sub-cohort and **−0.0042** on Zhu. H9 was measured once and now holds twenty times on
the cohorts it was measured for.

So the correct statement is narrower than F1's and better supported: the within-backbone margin is
**not a universal zero**, it is a cohort-dependent quantity that is zero on the cohorts carrying the
headline gains and non-zero on two cohorts whose arms are all below their floors. Δ on the decisive
cohorts remains mostly a change of descriptor, which is what the paper says.

### What the manuscript must change

1. **Every per-cohort within-descriptor margin is quoted as a seed interval**, with the confirmation
   draw named as the confirmation draw where it is given. Zhu's +0.109 may not stand alone, because
   it is outside its own twenty-seed interval.
2. **H9 is restricted** to the cohorts where it was claimed and survives — the clean ParkinsonHW
   sub-cohort and Zhu — and the discussion states that PaHaW and Drotár–Dobeš leave the band in
   opposite directions, both below their floors.
3. The range quoted in prose becomes **+0.070 to +0.072** over twenty partitions rather than +0.086
   to +0.109 from one. *Corrected after checking the manuscript:* this was written above as "the
   abstract's range", which was wrong. The abstract quotes the task-slot margins (+0.152 and
   +0.119) and the pooled +0.000, and needs no change from this addendum; the within-descriptor
   range appears in the introduction's contribution list, the results, the discussion and the
   conclusions, which are the four places changed.

### Addendum M closes

Both declared runs are complete, every hypothesis has a reading fixed before the numbers, and the
stop rule was not reached. Nothing here raises any cohort above its acquisition floor, and nothing
here speaks to transfer, which addendum L measured and found absent. No further arm, cohort, seed or
comparison enters this addendum; an extension is a new dated addendum.

**Declared limitation, repeated because this addendum is the one most likely to be over-read.**
Twenty seeds of the same design over the same participants bound split sensitivity, not
generalisation. A margin that survives twenty partitions of ParkinsonHW is still a margin measured
on those participants, with that cohort's acquisition channel, under that task set.

## L-correction 1 — "below the floor in all six" is wrong for Zhu (written 2026-12-15, while the manuscript was taking the sentence)

The closure of addendum L above reads, twice, that L1's macro F1 at the uncalibrated threshold is
below the acquisition floor **in all six cohorts**, and the second of the two sentences it authorises
the manuscript to take repeats it. Checked against `runs/addendum_l_report.json` while that sentence
was being written into the paper: it is below in **five** of the six. **Zhu is above its own floor**,
0.5695 against 0.4727, by 0.097. Zhu's floor is the lowest in the study — both probe features are
constant in that release, so the probe is at chance by construction — which is why the exception is
there and why it says nothing in favour of the transfer.

The closure text above is **not rewritten**, because what an addendum recorded on the night it closed
is the record. This note is the correction, dated, and the manuscript carries the corrected count:
five of six, with Zhu named as the exception. Nothing else in the closure moves — L1 is still below
every frozen arm in all six targets, the bar was still cleared in zero cohorts, the second trigger
still did not fire, and `floor_crossings` is still empty, since no cohort crosses a floor it did not
already clear with K1.

## Addendum N — the equivalence reading of the handcrafted contrast (written 2026-12-16, with the point estimates already seen)

The manuscript is being narrowed to one question: whether the minimap improves on the static image
under the same descriptor, and how near it comes to the handcrafted feature set. The second half of
that question is an equivalence question, and this addendum declares how it will be answered, before
any table or sentence of the simplified manuscript exists.

**What was already registered.** The contrast `lpq_selected - kinematic83` on the participant
endpoint is not new. It belongs to the declared contrast family of the confirmation step and is
stored with a bootstrap 95 % interval, a p-value and its Holm-adjusted partner, in
`runs/<cohort>/e4_confirmation/contrasts.csv` for five cohorts and in
`runs/parkinsonhw/c2_clean_confirmation/contrasts.csv` for the clean ParkinsonHW sub-cohort.

**What is not registered, and is declared here.** Applying the equivalence procedure to that
contrast. Addendum I declared equivalence against a margin for the within-descriptor margin at slot
level only. Reading the handcrafted contrast the same way is a new analysis of frozen artefacts.

**The honesty clause, which is the point of this addendum.** The stored point estimates and 95 %
intervals of this contrast were read on 16 December 2026, while the simplification was being
planned, before this addendum was written. Approximate 90 % intervals were derived from them by hand
under a normal approximation, and the four outcomes below were assigned from those approximations in
conversation. This addendum therefore pre-registers a procedure that is already partly anticipated.
It is not a blind analysis and must not be described as one. What it does guarantee is the commit
order, that the inputs are frozen run artefacts no later step can change, and that the procedure is
fixed in writing before the manuscript takes a number from it. The precedent is addendum M's
treatment of M1, which was declared under the same limitation.

**The analysis, fully specified.**

- Endpoint: participant macro F1, the primary endpoint everywhere in this study.
- Contrast: `lpq_selected - kinematic83`, on the confirmation splits named above. No screening split
  enters, and no other arm pair.
- Interval: 90 % bootstrap percentile, the resampling unit the participant, the same resampler and
  the same seed that produced the stored 95 % intervals. The hand-derived normal approximations are
  discarded and do not appear in the manuscript.
- Margin: 0.03, the band measured in G1 and used for every equivalence claim in this study.
- Four outcomes, as in addendum I. Superior when the lower bound exceeds +0.03. Inferior when the
  upper bound falls below -0.03. Equivalent when the whole interval lies inside the band.
  Inconclusive otherwise.
- Power: MDE80 = 2.80 x SE, reported beside every inconclusive outcome, never omitted.
- Multiplicity: Holm over the six cohorts for the two-sided test, which is the declared family. The
  equivalence outcomes are reported per cohort without correction, and the manuscript says so.
- Sample size: the participants needed to resolve the margin are reported as
  n x (MDE80 / 0.03)^2, which is arithmetic under a fixed scaling of the standard error with the
  square root of n. It is an extrapolation, not a power simulation, and the manuscript says that too.

**Stop rule.** Nothing is fitted. No arm, cohort, seed, descriptor or endpoint enters this analysis
beyond the list above. An extension is a new dated addendum.

**Declared limitation, which the manuscript must carry.** An inconclusive outcome is not equivalence.
Where the interval is wider than the band, the finding is that the cohort cannot resolve the margin,
and no sentence of the manuscript may convert that into a claim that the two representations are
equal, comparable, on a par, or near one another. The same prohibition covers the discussion, where
practical considerations may be stated as practical considerations and must be labelled as not
following from the estimates.

## H6 is out of scope for this submission (noted 2026-12-16)

H6, the null-channel probe on Zhu, was registered in addendum E, ran as declared and held: the real
speed channel is worth +0.109 over the bare trace under LPQ, while the best of the three
information-free channels reaches +0.029, inside the measured band. That result stands and the run
stays where it is, in `runs/zhu/n1_null_channel`, `n1_null_screening` and `n1_null_confirmation`.

It is not reported in the Applied Sciences submission. Two reasons, both recorded because dropping a
result that favours the method is unusual enough to need one. A co-author read the probe as weak
evidence. And the spatial control that remains covers the same objection more directly: the circular
shift preserves the colour histogram and every per-stroke marginal exactly, so it is already a
varying channel with identical statistics, and it returns the score to the static baseline.

This is a scope decision, not a selection. The favourable result is the one being left out, the
addendum that registered it stays public, and the consequence is recorded here so that a reader of
the reproducibility package finds the hypothesis and the reason its section is absent rather than the
hypothesis alone. With H6 out, the mechanism evidence of the submission rests entirely on the
spatial controls, which raises rather than lowers the priority of running them on the clean
ParkinsonHW sub-cohort and on confirmation splits.

## Addendum O — the spatial controls on the clean ParkinsonHW sub-cohort (written 2026-12-16, before the run)

The narrowed manuscript rests its mechanism claim on the spatial controls alone, because the
null-channel probe left its scope. Those controls have never been run where the manuscript reports
its result. They ran on the **screening** partition, and on ParkinsonHW they ran on the **full
release**, whose sampling period separates the classes, rather than on the `new_dataset` PD plus
controls sub-cohort that every other number in the paper uses. Reporting a control from one cohort
beside an effect from another is the kind of mismatch a careful reader finds in a table footnote, so
this addendum declares the missing run before it happens.

**What runs.** Step E2 of `scripts/h3_selection_controls.py`, unchanged in its rendering, its feature
extraction, its selection rule and its tuning folds, on:

- the rows of the clean sub-cohort, selected by the rule addendum C2 fixed: `source_dir` is the
  positive source, or the label is the negative one;
- the **confirmation** design, master seed 20261219, five repeats of five outer folds and three
  inner folds, built over those participants only;
- four arms: `static:authentic`, `selected:authentic`, `selected:circular_shift` and
  `selected:joint_permutation`.

Nothing else changes. The controlled images are the ones already rendered for this corpus; no
renderer parameter, no candidate grid and no seed other than the design's is touched. The output
goes to `runs/parkinsonhw/c3_clean_controls/`.

**H26, declared with its direction and threshold.** If the margin on this sub-cohort is positional,
then destroying the correspondence between position along the stroke and the value painted there
must remove it. H26 requires **both** control arms to fall to within $\pm 0.03$ of
`static:authentic` on the participant endpoint, while `selected:authentic` stays at least $0.03$
above it. Any other pattern fails H26, and the failure is reported.

Three ways this can fail, all of which are results and none of which is a reason to re-run:
`selected:authentic` may not carry a margin on the confirmation partition of this sub-cohort, in
which case the control has no target and H26 fails for the reason H4 failed under the backbone; a
control may fall **below** the static baseline rather than to it, which would say the controlled
image is worse than no channel at all; or a control may keep the margin, which would say the
classifier reads the channel's distribution and not its position, and would remove the manuscript's
mechanism claim entirely.

**Stop rule.** One run, four arms, one sub-cohort, one design. No second seed, no other corpus, no
variant of the control. If H26 fails, the manuscript reports that it failed; it does not acquire a
different control.

## Addendum P — corpus-level equivalence for the first estimand, and the scope of the task-property test (written 2026-12-16)

Two decisions the narrowed manuscript needs, neither of which is a new experiment.

**P1, the equivalence reading of the within-descriptor margin.** Addendum~N declared the equivalence
procedure for the handcrafted contrast. The same procedure is needed for the first estimand, the
selected minimap minus the static image under the same descriptor, and no addendum has declared it:
addendum~I declared equivalence at **slot** level, over a family the narrowed paper no longer
carries, and a verdict computed on a slot does not transfer to a corpus. The procedure is the one
addendum~I fixed and addendum~N restates: the $90\,\%$ bootstrap percentile interval of the paired
margin, participant as the resampling unit, the same resampler and seed as the stored $95\,\%$
intervals, read against $\delta = 0.03$ with the four declared outcomes, and MDE$_{80}$ beside every
inconclusive one. Holm over the six corpora for the two-sided test; the equivalence outcomes
uncorrected and reported as such.

The same honesty clause as addendum~N applies and is repeated rather than referenced. The point
estimates and the stored $95\,\%$ intervals of this contrast have been read, many times, in the
full study. This is pre-registration of a **procedure** over frozen artefacts, and the guarantee is
the commit order, not blindness. The expected outcome is declared so that it can fail: we expect
*inconclusive* on most corpora, because the MDE$_{80}$ of five of the six already exceeds the margin,
and an *equivalent* verdict anywhere other than Character Trajectories would be a surprise.

**P2, the task-property test, and why no new analysis is written for it.** The narrowed manuscript
asks what the two corpora carrying the margin have in common, and its candidate answer is the
registered property, whether the task fixes the figure. Checked while planning this work: only
**two** corpora admit a within-corpus contrast of that property, PaHaW with one figure-imposed slot
against seven, and DiaGraMo with ten against four. Every other corpus is of one kind throughout.

That is exactly the configuration addendum~I's restricted permutation was built for, and it has
already run: the property is entered with corpus fixed effects, re-labelled only inside corpora,
giving $\binom{8}{1}\binom{14}{10} = 8{,}008$ assignments enumerated exactly. The coefficient is
$-0.0090$ and $3{,}128$ assignments are at least as extreme, exact $p = 0.391$ against an attainable
minimum of $0.00012$. H14 failed; H15, the null, held.

No new test is written, because a new one would be the same test. What this addendum records is the
**scope decision**: that result is carried into the narrowed manuscript as the within-corpus evidence
about the property, while the thirty-slot layer it was computed inside is not. The manuscript must
say that the test is a within-corpus contrast estimated from two corpora, that it is the registered
one, and that it failed. Carrying a failed registration forward while dropping the layer around it
is reported here so that it cannot look like a choice made after seeing which way it pointed: it
points against the paper's own candidate explanation.

## Addendum O closed — H26 fails, and the mechanism claim does not survive the move (2026-12-16, right after the run)

The run declared above has happened, once, as declared. `runs/parkinsonhw/c3_clean_controls/`.
On the clean sub-cohort and the confirmation splits, participant macro F1:

| arm | score | over `static:authentic` |
|---|---|---|
| `static:authentic` | 0.7568 | |
| `selected:authentic` | 0.8432 | $+0.0864$ |
| `selected:circular_shift` | 0.7985 | $+0.0418$ |
| `selected:joint_permutation` | 0.8693 | $+0.1125$ |

**H26 fails, and it fails in the third of the three ways the addendum named.** The circular shift
does not return the score to the static level: it keeps about half the margin, $+0.0418$, which is
outside the $\pm 0.03$ band H26 required it to fall into. The joint permutation does not merely keep
the margin, it **exceeds the authentic arm**, $0.8693$ against $0.8432$, so on this sub-cohort the
controlled image is the better image.

What this costs. The manuscript's mechanism claim is that displacing the painted values along each
stroke removes the gain and returns the score to the static image, and that therefore the gain is
positional. On the screening partition of the **full release** that is what happened: $0.738$ down
to $0.637$ against a static baseline of $0.640$. On the sub-cohort and the partition where the
paper reports its result, it does not happen. Since H6 left the paper's scope with the null-channel
probe, the manuscript now has **no surviving mechanism evidence for its headline effect**.

Two honest qualifications, neither of which rescues the claim. First, two things differ between the
two runs, the cohort and the partition, so this does not establish which of them the old result
depended on; a screening-partition control on the clean sub-cohort would separate them, and is not
run here because addendum~O's stop rule forbids a second run and because the question it would
answer is not the one the paper asks. Second, the selection differs by arm, as it must, since the
encoding is chosen inside training on whichever features that arm has: the authentic and permuted
arms both choose `speed_pressure_altitude` in nineteen of twenty-five folds, while the shifted arm
spreads over three encodings. That is the pipeline behaving as declared, not an artefact.

None of this is re-run, re-seeded or re-scoped. The margin itself is untouched: `selected:authentic`
is $+0.0864$ over the static image here, which is the number the paper already reports. What has
gone is the account of **why**.

The manuscript is to be corrected accordingly: the mechanism sentences in the abstract, the
introduction's contribution list, the results, the discussion and the conclusions all assert the
control removes the gain, and all of them are now wrong for the cohort they are about. The paper
reports an effect it cannot explain, and says so.

## Addendum P1 closed — the four outcomes, assigned once, for both estimands (2026-12-16)

`scripts/m5_equivalence.py`, output in `runs/across_cohorts/equivalence_corpus.csv`. Nothing was
fitted: every number re-slices the archived predictions of the runs the paper already reports from,
with the stored bootstrap seed, the stored randomisation seed and the stored resampler. The 90 %
percentile pair is the only thing that is new.

**The first estimand**, the selected minimap minus the static image under the same descriptor, read
from the addendum~F runs:

| corpus | $\hat\Delta$ | 90 % interval | outcome |
|---|---|---|---|
| ParkinsonHW, clean | $+0.086$ | $[+0.012, +0.160]$ | inconclusive |
| Zhu et al. | $+0.109$ | $[+0.047, +0.175]$ | **superior** |
| DiaGraMo | $-0.021$ | $[-0.044, +0.001]$ | inconclusive |
| Drotár–Dobeš | $+0.010$ | $[-0.020, +0.041]$ | inconclusive |
| PaHaW | $+0.002$ | $[-0.037, +0.040]$ | inconclusive |
| Character Trajectories | $+0.008$ | $[+0.005, +0.011]$ | **equivalent** |

One superior, one equivalent, four inconclusive. **The second estimand**, the same minimap minus
`kinematic83`, read from the confirmation runs: DiaGraMo $-0.079$, $[-0.124, -0.034]$, **inferior**;
Character Trajectories $-0.009$, $[-0.014, -0.004]$, **equivalent**; the other four inconclusive,
Zhu the nearest miss at $[-0.196, -0.027]$, whose upper bound clears $-\delta$ by $0.003$. Holm
inside each family of six: for the first estimand Zhu $0.031$ and Character Trajectories $0.0006$
survive; for the second, DiaGraMo and Character Trajectories at $0.023$.

**The prediction P1 made was right in five rows of six and wrong in the sixth**, which is recorded
because the addendum declared it so that it could fail. We expected inconclusive on most corpora and
said an equivalent verdict anywhere but Character Trajectories would be a surprise; there was none.
The hand-derived normal approximations used in conversation on 16 December put Zhu at *inferior*,
and the bootstrap puts it at *inconclusive*. Those approximations are discarded, as addendum~N said
they would be, and this is the reason the addendum insisted the procedure be the arbiter.

**A presentational hazard the manuscript must handle, not hide.** The verdicts above are computed
where the registration put them, on the confirmation partition. The manuscript leads with the mean
over the twenty fresh partitions of addendum~G, and the two estimates of the same quantity differ:
Zhu is $+0.109$ on the confirmation split against $+0.070$ over twenty, and Drotár–Dobeš is $+0.010$
against $+0.032$. Neither is wrong and neither replaces the other — the twenty-seed mean is the more
stable point estimate, the confirmation split is the registered inferential artefact and the only
one with a declared interval. The manuscript must print both, say which number each verdict belongs
to, and never let a reader attach *superior* to a number it was not computed from.

Required participants to resolve the margin at each corpus's own measured precision, first estimand:
$908$, $765$, $447$, $365$, $368$, $30$. These supersede any earlier figure; they are an
extrapolation from one standard error, as addendum~N insisted the column be labelled, and they
differ by one participant from the values in `runs/across_cohorts/power.csv` only because that file
rounds where this one takes the ceiling.
