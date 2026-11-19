# Results — pseudodynamic minimaps on cohorts beyond PaHaW

Written after the runs. Protocols, fixed before any model was fitted, are in
[`protocols/`](protocols/); the numeric tables generated from the run outputs are in
[`RESULTS-tables.md`](RESULTS-tables.md); every figure below is reproducible with the
numbered scripts in [`scripts/`](scripts/).

The question the project set out to answer: **does the VISAPP 2027 method carry information in
cohorts other than PaHaW?** It does, in two of them, clearly. But answering it honestly forced
a second question that turned out to matter more, and that is where this report starts.

---

## 1. The short answer

Participant-level macro F1 on the **confirmation** splits (master seed 20261219, never used
for screening). "Best minimap arm" is a frozen ImageNet ResNet18 over a minimap whose encoding
was chosen **inside each outer training set**, never on test scores. The last column is the
addendum D control: what a classifier reaches from **two numbers that contain no handwriting
at all** — the device sampling period and the session clock origin.

| Cohort | n | Task | Static trace | **Best minimap** | Kinematic | **Capture floor** | Verdict |
|---|---|---|---|---|---|---|---|
| PaHaW (reference) | 75 | writing + spiral | 0.635 | 0.636 | 0.650 | **0.642** | nothing above the floor |
| ParkinsonHW, full cohort | 76 | spiral tracing | 0.598 | 0.931 | 0.837 | 0.645 | gain, cohort confounded |
| **ParkinsonHW, clean sub-cohort** | 51 | spiral tracing | 0.757 | **0.925** | 0.854 | 0.666 | **transfers** |
| **Zhu et al. 2025** | 58 | finger spiral + wave | 0.627 | **0.879** | 0.843 | **0.473** | **transfers** |
| Drotár–Dobeš | 120 | children's handwriting | 0.767 | 0.777 | 0.783 | **0.929** | does not transfer; cohort confounded |

Four findings.

1. **The method transfers to Parkinson's disease on constrained drawing tasks, and clearly.**
   On Zhu et al. the minimap arm beats the static trace by **0.252** macro F1 (95 % CI
   [0.131, 0.374], Holm *p* = 0.004) in a cohort whose capture floor is literally zero — both
   capture descriptors are constant there, so the arm sits at chance, 0.473. On the clean
   ParkinsonHW sub-cohort the gain is **0.168** over static (Holm *p* = 0.047) and **0.259**
   over its floor (Holm *p* = 0.032). Both reappear on fresh splits, both survive Holm
   correction, and both are many times the project's 0.03 noise floor.

2. **It does not transfer to children's free handwriting.** On Drotár–Dobeš the four
   competitive pipelines land inside 0.025 macro F1 of each other on both split sets. This
   replicates what DiaGraMo showed, on a second, independent dysgraphia cohort.

3. **The spatial controls track the gain and nothing else.** Where the minimap helps, shifting
   the signal along the stroke destroys the gain (−0.06 to −0.11); where it does not, the
   shift changes nothing (±0.03). That is direct evidence for the paper's localisation claim,
   and it is a cheap test to run on a new cohort *before* committing to the representation.

4. **Three of these five widely-used cohorts are partly or wholly separable from capture
   metadata, and one of them is PaHaW.** This is the result that was not expected, it is
   stated in full in §4, and it changes how every absolute number in this literature —
   including the ones in the VISAPP paper — should be read.

---

## 2. What was run

Four new cohorts plus PaHaW, all through the identical pipeline: same renderers, same LPQ,
same SVM grid, same 5 × 5 participant-stratified folds with 3 inner tuning folds, same
majority fusion, same bootstrap and randomisation.

| Cohort | Participants | Recordings | Channels available | Encodings |
|---|---|---|---|---|
| PaHaW | 75 (37 PD / 38 H) | 597, 8 tasks | all seven | nine |
| ParkinsonHW | 76 (61 PD / 15 H) | 148, 2 tasks | x, y, t, pressure, GripAngle | static, S, P, G, SPG |
| Zhu et al. 2025 | 58 (28 PD / 30 H) | 116, 2 tasks | x, y, t | static, S |
| Drotár–Dobeš | 120 (57 DYS / 63 TD) | 120, 1 each | all seven | nine |
| SVC2004 | 40 writers, 1,600 signatures | — | all seven | nine (verification) |

Two declared geometry arms throughout: **V0** (the paper's per-recording canvas fit, 4 px
stroke) and **V3** (fixed physical scale per task, 8 px stroke, from the DiaGraMo lessons).
Experiments E1–E4 as declared in [`protocols/PROTOCOL-common.md`](protocols/PROTOCOL-common.md).

---

## 3. Cohort by cohort

### 3.1 Zhu et al. 2025 — a finger on a phone, and the method still works

The only cohort where the instrument changes completely. No pressure, no pen angles: the
method is reduced to its single most basic claim — *colour the trace by speed*.

| Arm | Screening | Confirmation |
|---|---|---|
| capture artefact (2 numbers, no handwriting) | — | 0.473 |
| LPQ static trace | 0.683 | 0.627 |
| LPQ speed minimap (chosen in training) | 0.750 | 0.736 |
| 83 kinematic attributes | 0.808 | 0.843 |
| **ResNet18 on the speed minimap** | **0.886** | **0.879** |
| ResNet18, geometry also chosen in training | — | **0.900** |

The speed minimap beats the static trace at every stage: +0.103 in E1 (Holm *p* = 0.008),
+0.067 under training-only selection, and +0.252 once a frozen ImageNet backbone replaces LPQ
(Holm *p* = 0.004, confirmed on fresh splits). It is also above the kinematic baseline (+0.036
on confirmation), though that difference does not clear the noise floor.

The spatial controls are decisive: circular shift drops the arm to 0.688 and joint permutation
to 0.649, both back at the static level. **The gain is in where the speed sits along the
trace, not in its distribution.**

This is the cleanest cohort in the study. Every recording starts its clock at zero and every
device samples at 60 Hz, so the two capture descriptors are constant and the floor is exactly
chance. Forty-three of the 83 kinematic attributes are also constant here, for want of
pressure and pen angles — and the method still wins, on three columns of data.

### 3.2 ParkinsonHW — a real gain, inside a contaminated dataset

**The contamination.** E1 put the strongest contrasts in the GripAngle channel, which was
suspicious enough to test. The acquisition-source control
([addendum A](protocols/PROTOCOL-parkinsonhw.md)) came back not "above chance" but
**perfect**: the 83 kinematic attributes separate the two PD directories with macro F1 = 1.000.
One line of raw data explains it:

| group | recordings | median contact time step |
|---|---|---|
| `hw_dataset/control` | 30 | 7 ms (28) / 9 ms (2) |
| `hw_dataset/parkinson` | 50 | **9 ms** (all 50) |
| `new_dataset/parkinson` | 68 | 7 ms (all 68) |

The PD recordings of `hw_dataset` were sampled at ≈111 Hz and everything else at ≈143 Hz. A
classifier given only the sampling period and the clock origin reaches:

| sub-cohort | capture artefact | best real arm |
|---|---|---|
| full cohort (76) | 0.645 | 0.931 |
| `hw_dataset` only (40) | **0.973** | 0.950 |
| `new_dataset` PD + controls (51) | 0.666 | 0.925 |

So the within-source control that addendum A proposed as the *clean* comparison is in fact the
*most* confounded one. **The only defensible sub-cohort is `new_dataset` PD plus the
controls**, where the sampling period does not separate the classes.

**Inside that clean sub-cohort** (36 PD / 15 H, confirmation splits):

| Arm | macro F1 | 95 % CI |
|---|---|---|
| capture artefact | 0.666 | [0.535, 0.783] |
| LPQ static trace | 0.757 | [0.648, 0.849] |
| LPQ minimap, chosen in training | 0.843 | [0.734, 0.928] |
| 83 kinematic attributes | 0.854 | [0.743, 0.937] |
| **ResNet18 on the minimap, chosen in training** | **0.925** | [0.850, 0.986] |

The minimap arm is **+0.168** above the static trace (CI [0.071, 0.275], Holm *p* = 0.047) and
**+0.259** above the artefact floor (CI [0.103, 0.414], Holm *p* = 0.032), both surviving Holm
over the family of fifteen pairwise contrasts, on splits never used for screening; screening
and confirmation agree to 0.001. As on Zhu, the spatial controls erase the gain (selected
0.738 → shifted 0.637 → permuted 0.624, Holm *p* = 0.008 for the permutation).

**Caveats this cohort cannot shed.** 15 controls against 61 patients; participant identity
assumed to equal file identity, because the distribution provides no participant key; and an
artefact floor of 0.666 even in the clean subset.

### 3.3 Drotár–Dobeš — the fullest channel set, and the worst confound

The only new cohort with all seven channels and an explicit contact flag, 120 children, one
recording each. Every one of the nine encodings is available. The handwriting result is a
clean null:

| Arm | Screening | Confirmation |
|---|---|---|
| LPQ static trace | 0.778 | 0.767 |
| LPQ minimap, chosen in training | 0.783 | 0.777 |
| 83 kinematic attributes | 0.759 | 0.783 |
| ResNet18 on the minimap | 0.776 | 0.762 |
| ResNet18, geometry also chosen in training | — | 0.779 |
| **capture artefact (2 numbers, no handwriting)** | — | **0.929** |

Six handwriting arms inside 0.025 macro F1 of each other — and a two-number capture classifier
0.15 **above** all of them. The median sampling step is 8 ms for every child, so that arm is
effectively the session clock alone, and the raw numbers are stark:

| class | n | median first timestamp | range |
|---|---|---|---|
| TD | 63 | 1.70 × 10⁸ | 5.1 × 10⁵ – 1.77 × 10⁸ |
| DYS | 57 | 1.39 × 10⁹ | 3.2 × 10⁵ – 4.29 × 10⁹ |

**A single threshold on the clock origin classifies 95 % of this cohort.** The two classes
were captured in separable sessions or machine states. The clock cannot reach the rendered
images — they contain only position, pressure and angles — so this does not explain the null;
if anything it makes the null stronger, since the handwriting representations fall short of a
shortcut that has nothing to do with handwriting. But it does mean that **any** result on this
dataset, including the ~80 % the dataset's own authors report and the 0.78 our pipelines
reach, has to be read against a 0.93 metadata baseline.

On the method itself: in E1 the individual dynamic encodings sit 0.02–0.04 above static
(altitude 0.803 against 0.765, the largest), nothing survives Holm, and training-only
selection recovers +0.005 — the encoding exists but cannot be chosen. The spatial controls do
not hurt (−0.026, −0.011), exactly as on DiaGraMo and opposite to PaHaW. Two independent
children's-handwriting cohorts now agree.

The fixed-physical-scale arm, which *helped* on DiaGraMo, **hurts** here (V3 below V0 for
every encoding, up to −0.080). These are free multi-line pages while DiaGraMo's winning tasks
were single graphomotor figures — the geometry is a cohort decision, not a setting.

### 3.4 PaHaW — the regression control, and an uncomfortable reading

The paper's own cohort, run through this project's pipeline on its literature-fixed T2–T4
subset:

| Arm | published | PDM2 screening | PDM2 confirmation |
|---|---|---|---|
| LPQ static trace | 0.6143 | 0.596 | 0.603 |
| LPQ minimap, chosen in training | 0.6449 | 0.614 | 0.641 |
| 83 kinematic attributes | 0.6279 | 0.631 | 0.657 |
| ResNet18 on the minimap | 0.6021 | 0.626 | 0.599 |

Same band, same ordering of magnitudes, same conclusion: on PaHaW nothing separates the four
arms. This is not a bit-exact reproduction and does not claim to be — this project's timestamp
repairs break about two segments per recording and the tuning design differs from the paper's
selection plan — but it confirms the package still produces PaHaW's known difficulty level
after the changes listed in §6.

Over all eight tasks, the encoding sweep gives V0 static 0.593 and V0 PAZ 0.627; the
fixed-scale arm is slightly higher (V3 static 0.626, V3 SAZ 0.670), with every interval
overlapping every other. The spatial controls were run here too: selected minimap 0.590
against static 0.604, circular shift 0.586, joint permutation 0.607 — every contrast inside
the noise floor. **Under this pipeline PaHaW sits with the dysgraphia cohorts, not with the
two Parkinson drawing cohorts**, which is consistent with the paper's own stated conclusion
that no contrast survived multiplicity correction.

And then the capture floor, on the same confirmation splits:

| Arm | macro F1 |
|---|---|
| **capture artefact (2 numbers, no handwriting)** | **0.642** |
| LPQ static trace | 0.635 |
| LPQ minimap, chosen in training | 0.636 |
| 83 kinematic attributes | 0.650 |
| ResNet18 on the minimap | 0.630 |

All four handwriting pipelines are inside 0.01 of a classifier that sees only the session
clock. §4 says what to do with that.

### 3.5 SVC2004 — reading and rendering verified

1,600 signatures, 40 writers, the same seven channels as PaHaW, labels genuine versus skilled
forgery. All declared counts match, all values finite, all contact flags binary; 1,093 of
333,133 samples carry undocumented `button_status` values 2–5 and are treated as pen-up. All
nine encodings render for all 1,600 signatures in both geometries with no empty image.

Writer-independent genuine-versus-forged macro F1 (5-fold `GroupKFold` over the 40 writers):

| static | S | A | Z | P | SAZ | SPA | SPZ | **PAZ** |
|---|---|---|---|---|---|---|---|---|
| 0.491 | 0.528 | 0.533 | 0.533 | 0.564 | 0.576 | 0.581 | 0.589 | **0.613** |

This is the cleanest possible demonstration that the channels are wired correctly. A skilled
forgery is drawn to reproduce the static shape and cannot reproduce the dynamics, so the static
trace **should** sit at chance — it does, at 0.491 — and every dynamic encoding **should** rise
above it, roughly in order of how many channels it carries. It does, monotonically.

Nothing here is a clinical finding, and the participant-level protocol deliberately was **not**
applied: every writer contributes recordings of both classes, which is precisely what "the
participant is the unit" forbids. One verification-only deviation is recorded in the protocol:
the solver is capped at 2,000,000 iterations, because `C = 100` with a linear kernel on 1,280
training signatures does not converge in practical time with libsvm's default.

---

## 4. The capture floor, and what it does to this literature

Addendum D was written because one cohort failed its confound check, and it was then run
everywhere — including on the cohorts where the method already looked good, because a check
that only runs when you expect to pass it is not a check. The arm is two numbers per
recording: the median contact time step and `log10` of the first timestamp. Neither can be
produced by how a person writes.

| Cohort | capture floor | best handwriting arm | margin |
|---|---|---|---|
| Zhu et al. 2025 | **0.473** (both descriptors constant) | 0.879 | **+0.41** |
| ParkinsonHW, clean sub-cohort | 0.666 | 0.925 | **+0.26** |
| ParkinsonHW, full cohort | 0.645 | 0.931 | +0.29 |
| ParkinsonHW, `hw_dataset` subset | **0.973** | 0.950 | −0.02 |
| PaHaW | **0.642** | 0.650 | +0.01 |
| Drotár–Dobeš | **0.929** | 0.783 | **−0.15** |

Read it row by row.

- **Zhu et al.** has no capture shortcut at all. Its result is the firmest thing in this study.
- **ParkinsonHW's clean sub-cohort** clears its floor by 0.26, twice over (screening and
  confirmation). Its `hw_dataset` subset does not clear it at all, and anything published on
  that subset is suspect.
- **PaHaW** does not clear its floor. Four pipelines, including the paper's own, sit within
  0.01 of a session-clock classifier.
- **Drotár–Dobeš** is below its floor by 0.15.

What this does **not** mean. It does not mean those published results are wrong, and it does
not mean the pipelines are reading the clock: the renderers never see a timestamp origin, and
the LPQ descriptor is computed from pixels. A metadata shortcut existing in a cohort does not
prove a given model used it. What it does mean is that **the absolute level of a score on these
cohorts is not by itself evidence that handwriting was measured**, because a trivial classifier
reaches the same level from the session metadata. The quantity that carries evidence is the
*margin over the cohort's own capture floor*, and that margin has to be reported.

For the VISAPP 2027 paper specifically: its conclusion was already that no contrast survived
multiplicity correction, and that honesty is what makes this addendum an extension of the
paper's argument rather than a contradiction of it. The sharper statement available now is
that on PaHaW the *absolute* level, not only the differences between methods, is within reach
of acquisition metadata — and that saying so is more useful to the field than another 0.02.

**Recommendation for the next paper, in one line:** report the capture floor of every cohort
alongside every result, as routinely as the class balance.

---

## 5. What this means for the method

**When the minimap helps.** Both cohorts where it transfers share a profile: Parkinson's
disease, a short and *constrained* drawing task (trace this spiral, follow this wave), one
continuous stroke, and a dynamic signal whose variation is localised along a trajectory whose
shape is largely fixed by the task. When the shape is given, everything that distinguishes the
classes is in *how* the pen moved along it — exactly what the minimap encodes and the static
trace throws away.

**When it does not.** Free handwriting by children, where the shape itself carries the
diagnosis, where the page is multi-line, and where a static trace already reaches 0.77. There
the dynamics add nothing the geometry has not already given, and the canvas fit that must
shrink a whole page costs more than the colour channels gain.

**LPQ is the weak link, not the encoding.** In both cohorts where the method transfers, the
jump comes from replacing LPQ with a frozen ImageNet backbone on the same images: Zhu
0.736 → 0.879, ParkinsonHW 0.843 → 0.925. The 64 × 64 downsampling that reviewer 1 questioned
is discarding most of what the minimap puts in.

**Reviewer 1's question about absolute size has a cohort-dependent answer.** Fixed physical
scale helped on DiaGraMo, is neutral-to-positive on ParkinsonHW and PaHaW, and hurts on
Drotár–Dobeš and Zhu. Letting the training data choose the geometry (addendum B) is never
worse than fixing V0 and is better on Zhu (0.879 → 0.900).

---

## 6. What changed in the package

- **Added**: `sampling.py` (the two timestamp repairs), `scaled_image.py` (fixed physical
  scale, copied from the DiaGraMo expansion), and five readers — `data_parkinsonhw.py`,
  `data_zhu.py`, `data_drotar.py`, `data_svc2004.py`, `data_pahaw.py`.
- **Modified**: `evaluation.run_nested_cv` gained an optional `positive_label` argument whose
  default is PaHaW's `PD`, so existing callers are untouched. That is the only edit to a
  pre-existing file; `git diff src/` shows nothing else.
- `data.py` — the PaHaW reader the paper used — is **not** touched, so it keeps reproducing the
  published results exactly.
- The package's own test suite passes (61 tests). Three tests error for a reason that predates
  this work: they load `experiments/…/config.json` and `scripts/analyze_*.py`, which were not
  copied into PDM2 from the reproducibility repository.

**Incidental finding.** The paper's PaHaW reader does not negate `y`, so every minimap figure
in the VISAPP 2027 paper is **mirrored top to bottom** — `runs/visual_check/pahaw_axis.png`
shows task 4 reading as *les* only after negation. No number in the paper is affected: a
vertical reflection permutes LPQ histogram bins identically for every image, and both the
standardiser and an SVM with an isotropic kernel are invariant to a fixed permutation of
features. The new readers negate `y`; PaHaW is left as published so that it keeps working as
the regression control.

---

## 7. Limits, stated plainly

- Every cohort here is small. 51, 58, 75 and 120 participants give wide intervals, and the
  single-cohort gains, large as they are, rest on 15 to 63 participants per class.
- ParkinsonHW carries an artefact floor of 0.666 even in its clean sub-cohort, and its
  participant identity is assumed, not given.
- Zhu et al. supports only two encodings, so it tests the *principle* of the minimap, not the
  paper's nine-encoding design.
- Drotár–Dobeš was analysed as one whole recording per child because the published files carry
  no task boundaries. The images show eight clearly separated lines, so segmenting them is
  feasible — and it is the obvious next study, declared rather than quietly done here.
- The capture floor is a floor, not an attribution. It bounds how much of a score *could* be
  acquisition; it does not show that any particular model used it.
- Nothing here was selected after seeing a result except where an addendum says so, and each
  addendum states what it replaces and why.

## 8. The obvious next steps

1. **Write up the capture floor on its own.** It is short, it is ten lines of code, it applies
   to five datasets in common use, and it reframes a whole literature's absolute numbers. This
   is the most publishable thing in this report.
2. **Segment Drotár–Dobeš into its tasks** and re-run. It is the only new cohort with all seven
   channels, and the per-task axis the paper's protocol is built on is currently missing.
3. **Replace LPQ** in the paper's pipeline. Both transfers came from the backbone, not from the
   descriptor, and the 64 × 64 reduction is the stated suspect.
4. **Reconcile DiaGraMo**'s local ZIP with the September 2026 run, add it as a sixth cohort to
   §1, and measure its capture floor too; it is the second dysgraphia cohort and would make
   that null a pair.
