# Results — pseudodynamic minimaps on cohorts beyond PaHaW

Written after the runs. Protocols, fixed before any model was fitted, are in
[`protocols/`](protocols/); the numeric tables generated from the run outputs are in
[`RESULTS-tables.md`](RESULTS-tables.md); every figure below is reproducible with the
numbered scripts in [`scripts/`](scripts/).

The question the project set out to answer: **does the VISAPP 2027 method carry information in
cohorts other than PaHaW?** It does, in two of them, clearly, and the pattern of where it does
and does not is consistent across all seven. But answering it honestly forced a second question
that turned out to matter more — and the one experiment designed to test the pattern under
controlled conditions came out against it. Both are in §1.

---

## 1. The short answer

Participant-level macro F1 on the **confirmation** splits (master seed 20261219, never used
for screening). "Best minimap arm" is a frozen ImageNet ResNet18 over a minimap whose encoding
was chosen **inside each outer training set**, never on test scores. The last column is the
addendum D control: what a classifier reaches from **two numbers that contain no handwriting
at all** — the device sampling period and the session clock origin.

| Cohort | n | Task | Static trace | **Best minimap** | Δ | **Δ within descriptor** | Kinematic | **Capture floor** | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| PaHaW (reference) | 75 | writing + spiral | 0.635 | 0.636 | +0.002 | +0.002 | 0.650 | **0.642** | nothing above the floor |
| ParkinsonHW, full cohort | 76 | spiral tracing | 0.598 | 0.931 | +0.334 | +0.024 | 0.837 | 0.645 | gain, cohort confounded |
| **ParkinsonHW, clean sub-cohort** | 51 | spiral tracing | 0.757 | **0.925** | +0.168 | +0.014 | 0.854 | 0.666 | **transfers; +0.086 of it is the encoding** |
| **Zhu et al. 2025** | 58 | finger spiral + wave | 0.627 | **0.879** | +0.252 | −0.014 | 0.843 | **0.473** | **transfers; +0.109 of it is the encoding** |
| Drotár–Dobeš | 120 | children's handwriting | 0.767 | 0.777 | +0.010 | +0.010 | 0.783 | **0.929** | does not transfer; cohort confounded |
| DiaGraMo | 273 | 14 tasks, both kinds | 0.658 | 0.708 | +0.050 | −0.011 | 0.716 | 0.453 | no gain within a descriptor; see findings 5 and 8 |
| Character Trajectories | 853 rec. | 20 characters, one writer | 0.982 | 0.996 | +0.015 | +0.001 | 0.998 | 0.501 | null, as registered |

"Δ within descriptor" is the same best minimap arm against the bare trace under **its own**
descriptor (§3.8, addendum F). Where the best arm is the ResNet18 one — four of these rows — the
Δ beside it also changes descriptor, and the within-descriptor column is the part that is about
the encoding. Under LPQ alone the two transfers are +0.086 and +0.109.

Eight findings.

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

4. **Three of these widely-used cohorts are partly or wholly separable from capture
   metadata, and one of them is PaHaW.** This is the result that was not expected, it is
   stated in full in §4, and it changes how every absolute number in this literature —
   including the ones in the VISAPP paper — should be read.

5. **The one controlled test of the explanation failed.** The cross-cohort rule — the minimap
   helps when the label is not already in the shape — holds across every cohort here without
   exception, but between cohorts the instrument, the population and the task all change
   together. DiaGraMo lets the rule be tested inside one cohort: the same children, the same
   tablet, the same session, ten tasks whose figure is imposed and four whose shape is not.
   Hypotheses **H1** and **H2** were registered with their direction before the splits were
   drawn, and **both failed**: the margin is **+0.030** on the graphomotor tasks and **+0.069**
   on the writing tasks — the reverse of the prediction, and only the writing half clears the
   noise band. §3.6 reports it, and reports the two measurements that limit how much the
   failure can be read as evidence about dynamics at all.

6. **The reported margin is mostly a change of descriptor, not of encoding — now measured in
   every cohort.** Δ is the best minimap arm over `lpq_static`, and on four of six cohorts the
   best minimap arm is the ResNet18 one, so Δ spans two descriptors. Addendum C raised it on
   DiaGraMo; addendum F settled it everywhere. Against the bare trace **under the same
   descriptor**, the backbone gains at most **+0.024** on any cohort in the study, and +0.014,
   −0.014 and −0.011 on the three that carry a margin worth decomposing. The registered
   alternative H8 — that at least half of Δ survives — is refused on all three. The headline
   +0.168 and +0.252 are **+0.086 and +0.109 of encoding** plus **+0.154 and +0.265 of
   descriptor**, the latter being the identical bare trace read by ImageNet features instead of
   by LPQ. §3.8.

7. **A null channel is as good as a real one, for the backbone — and nowhere near it, for LPQ.**
   Added after addendum E. Painting a channel that carries nothing about the writer (acquisition
   order, smoothness-matched AR(1), white noise) leaves the LPQ arm at its static baseline while
   the real speed channel gains +0.109: the gain is the channel's **content**, which the spatial
   controls could not have shown, since they keep the real values. Under the frozen backbone every
   arm — bare trace, real minimap, white-noise minimap — lands at 0.88–0.91 on Zhu. §3.1.

8. **The rule survives the correction; DiaGraMo's middle position does not.** Under LPQ alone the
   ordering the whole study rests on is unchanged: +0.086 and +0.109 where the task fixes the
   figure, +0.002, +0.008 and +0.010 where the shape carries the label. But DiaGraMo, whose
   Δ = +0.050 placed it neatly between the two groups, has a within-descriptor margin of −0.021
   and belongs with the nulls. The cohort built to interpolate between the two regimes does not.
   And the descriptor advantage is **not** a constant: +0.265 and +0.154 where Δ is large,
   +0.061/+0.058/+0.013 elsewhere, and **−0.015 on PaHaW**. §3.8.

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
| DiaGraMo | 273 (156 HD / 117 TD) | 3,796, 14 task slots | all seven | nine |
| Character Trajectories | 853 recordings, one writer | 853, 3 declared pairs | x, y, t, force | static, S, P |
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

**Addendum E: the null-channel probe, and the +0.252 taken apart.** The spatial controls move the
*real* values, so they cannot tell whether the benefit is the channel's content or the mere act of
adding a channel that varies. So we painted channels that carry nothing about the writer — the
acquisition index as a ramp, an AR(1) sequence whose lag-1 autocorrelation is taken from that
recording's own signal so the smoothness matches, and white noise — through the identical renderer.
Confirmation splits, participant macro F1:

| arm | LPQ | frozen ResNet18 |
|---|---|---|
| static trace | 0.6272 | **0.8926** |
| real minimap (speed) | **0.7362** | 0.8787 |
| null: acquisition order | 0.6561 | 0.9137 |
| null: AR(1), smoothness-matched | 0.6125 | 0.8860 |
| null: white noise | 0.6154 | 0.8996 |

**H6 holds under LPQ, and it is a control this method had never faced.** The real channel gains
+0.109 (CI +0.036 to +0.189, *p* = 0.006); the nulls gain +0.029, −0.015, −0.012, every interval
across zero, every *p* ≥ 0.29. The gain is in what the channel contains. H7 — which predicted a
null would recover half the gain — is refused. The +0.029 is the ramp, the null declared weakest in
advance because it still encodes the trace's parameterisation, and it is reported at the edge of the
band rather than inside it.

**Under the backbone the question is moot, because there is no encoding gain to explain.** The bare
trace reaches 0.8926 and the real minimap 0.8787 (+0.014 for static, *p* = 0.64), with every null
in the same place. Nothing painted on the stroke changes what this descriptor does here.

**So Zhu's headline +0.252 is two things added together and credited to one.** It is the ResNet18
minimap (0.8787) over `lpq_static` (0.6272): an **encoding** gain of +0.109, which no null
reproduces and which the spatial controls remove, plus a **descriptor** gain — the backbone's bare
trace beats the LPQ minimap by +0.156 (CI +0.061 to +0.261) and its own minimap by +0.014. This is
the second cohort where a within-descriptor baseline removes the ResNet18 margin, after DiaGraMo,
and the first on confirmation splits.

**One unregistered reading, flagged as such.** The rule says the encoding helps when the label is
not already in the shape. Here the task fixes the figure, so the premise looked satisfied — but the
backbone reads the label off the bare trace at 0.893, so for *that* descriptor the shape does carry
it. If that survives the other cohorts, the antecedent of the rule is a property of the descriptor
rather than of the task. One cohort of 58 participants; recorded as a hypothesis, not a finding.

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

### 3.6 DiaGraMo — the one controlled test, and it came out backwards

The cohort this project most wanted. 273 children (156 with handwriting difficulty, 117
typically developing), one Wacom Cintiq 16, one session, 3,796 recordings across 14 task
slots — and crucially, **both regimes inside it**: ten graphomotor slots where the target
figure is imposed (spirals, loops, a saw, a rainbow) and four writing slots where it is not
(RCFT recognition, RCFT recall, dictation, copy). Every other comparison in this study changes
the instrument and the population along with the task; this one changes nothing else.

The reader was validated by reproduction before anything was fitted: it returns exactly the
counts of the independent September study (273 participants with recordings, 156/117, 3,796
recordings). Two differences from that study are recorded in the protocol — the two shared
timestamp repairs are applied here, and `y` is negated, which the September study did not do,
so its images were mirrored. That is metric-irrelevant for LPQ and **not** for ResNet18.

**E1, all 14 tasks.** Static 0.662, best encoding 0.672 on V0; V3 static 0.650, best 0.673.
A margin of **+0.010** over static — inside the noise band, and the same answer Drotár–Dobeš
gave.

**The registered contrast.** H1 predicted a larger minimap margin on the graphomotor slots
than on the writing slots; H2 predicted the writing margin would be within ±0.03 of zero.

| task set | static | LPQ minimap | ResNet18 minimap | Δ best over static |
|---|---|---|---|---|
| all 14 | 0.658 | 0.637 | 0.708 | +0.050 |
| graphomotor (10) | 0.616 | 0.599 | 0.647 | **+0.030** (CI −0.009…+0.070, *p*<sub>Holm</sub> = 1.00) |
| writing (4) | 0.635 | 0.623 | 0.703 | **+0.069** (CI +0.020…+0.119, *p*<sub>Holm</sub> = 0.036) |

**Both hypotheses fail.** The ordering is reversed, and only the writing half — where the rule
says the encoding should be useless — clears the noise band. The screening splits agree in
direction (+0.026 against +0.079), so it is not one unlucky partition. This is reported as a
failure of the explanation, not re-described as a secondary finding.

Two measurements bound what the failure can mean, and both point the same way.

1. **The whole margin is the ResNet18 arm.** The LPQ arm — the descriptor the method was
   defined with — sits at or below the static trace in every task set here: −0.021 on all 14,
   −0.018 on graphomotor, +0.012 on writing. An effect that appears under one descriptor and
   not the other is not well described as localised dynamics.

2. **Six acquisition descriptors beat every real arm — and they do it in exactly the half where
   the hypothesis broke.** Addendum B ran the floor per task set. The narrow two-feature floor
   is at chance in both halves (0.432 graphomotor, 0.424 writing), so no clock artefact is
   involved. The six-feature `acquisition_nuisance` arm — sample count, duration and four
   timing statistics, no handwriting among them — splits:

   | task set | narrow floor | six-feature nuisance | best image arm | kinematic 83 |
   |---|---|---|---|---|
   | graphomotor (10) | 0.432 | 0.593 | 0.647 | 0.650 |
   | writing (4) | 0.424 | **0.846** | 0.703 | 0.789 |
   | all 14 | 0.453 | 0.784 | 0.708 | 0.716 |

   On the writing slots, how much a child wrote and for how long predicts the diagnosis at
   **0.846**, far above anything computed from the handwriting itself; on the graphomotor
   slots the same descriptors fall *below* the static trace. Multi-line dictation and copy vary
   enormously in length between children, a single spiral does not, and a global CNN descriptor
   over a canvas-fitted page is well placed to read quantity off the ink. The experiments here
   cannot separate that from a genuine dynamic effect — but a margin obtained on a subset whose
   nuisance ceiling is 0.846 is not evidence against the rule either. The registered prediction
   failed; what the failure measures is mostly why that subset could not have tested it.

**The spatial controls say nothing is positional, and H3 is uninformative.** On all 14 tasks:
authentic 0.645, circular shift 0.669, joint permutation 0.648. Per task set (addendum B):

| task set | authentic | circular shift | joint permutation | cost of shift | cost of perm. |
|---|---|---|---|---|---|
| graphomotor (10) | 0.616 | 0.624 | 0.602 | −0.007 | +0.015 |
| writing (4) | 0.645 | 0.648 | 0.657 | −0.003 | −0.012 |

H3 predicted a larger cost on the graphomotor half. It is nominally there and it is nothing:
every value inside ±0.015, every interval across zero, every Holm-corrected *p* = 1.00.
Addendum B registered this outcome as likely **before** running it, with the reason — the
controls exist only for the LPQ arm, which has no gain on this cohort, so there is nothing
positional to destroy on either half. H3 is therefore reported as uninformative, not as
support.

**Addendum C: the missing experiment, run — and it dissolved what it was aimed at.** The spatial
controls described by the frozen ResNet18, on the identical control rasters (verified bit-identical
to the ones the LPQ controls used), screening splits:

| task set | ResNet18 static | ResNet18 minimap | circular shift | joint permutation |
|---|---|---|---|---|
| all 14 | 0.7139 | 0.7082 | 0.7087 | 0.7247 |
| graphomotor (10) | 0.6715 | 0.6599 | 0.6593 | 0.6723 |
| writing (4) | 0.7263 | 0.7188 | 0.6989 | 0.7164 |

**H4 fails.** It predicted both controls would cost more than +0.03 on the writing slots. They cost
+0.020 (shift, CI −0.002 to +0.042, *p*_Holm = 0.44) and +0.002 (permutation, CI −0.021 to +0.025,
*p*_Holm = 1.00). **H5 holds weakly**, as addendum C declared in advance it could only do: the
margin is not positional. The pre-declared confirmation run is not performed, because addendum C
made it conditional on a cost outside ±0.03 and neither is.

**The unregistered observation is the important one.** Making the controls interpretable required a
static trace described by the same backbone — the arm `resnet18_static`, which the pipeline did not
have. Against it, **the encoding adds nothing on this cohort in any task set**: 0.7263 against
0.7188 on writing (contrast +0.008 for static, CI −0.023 to +0.039, *p* = 0.64), 0.6715 against
0.6599 on graphomotor, 0.7139 against 0.7082 on all 14. Three task sets, one direction, every
contrast a null.

So the +0.069 margin that broke H1 and H2 is the headline definition of Δ — best minimap arm over
`lpq_static` — and on this cohort the best minimap arm is the ResNet18 one. That quantity is the
difference between **two descriptors over the same images**, not between two encodings under one
descriptor. Measured within the descriptor there is no margin here at all, which is why no control
could remove one.

This bears on the headline table beyond DiaGraMo: on four of the six cohorts with a participant
endpoint the best minimap arm is the ResNet18 one. Within LPQ the gains are +0.086 (ParkinsonHW
clean) and +0.109 (Zhu) — still far outside the noise band, and they are the gains the spatial
controls act on. Whether those cohorts keep a gain against a backbone static baseline is
**unmeasured**; it needs `resnet18_static` per cohort, which costs no rendering, and an addendum of
its own first. See §8 item 7.

### 3.7 UCI Character Trajectories — the null end of the rule, deliberately

Not a clinical cohort, and the only one where **the label is the shape**: a reader identifies a
character from ink alone. If the explanation is right, the static trace should already be
nearly sufficient and the minimap should add almost nothing. Declared as **H4** before any fit.

The archive does not ship trajectories: it ships differentiated, Gaussian-smoothed, normalised
and temporally aligned velocities. `scripts/x1_chartraj_extract.py` undoes the normalisation
and integrates. Every consequence is accepted rather than corrected and listed in the protocol,
including the one that matters most — timestamps are reconstructed as exact 5 ms steps, so this
cohort's capture floor is **chance by construction**, which makes it a check on the floor
procedure rather than a finding about the data. It passes: 0.501.

**Three declared character pairs** (u/v, o/a, m/n, chosen for shape similarity before any
metric). Static 0.982, best minimap 0.996, kinematic 0.998 — a margin of **+0.015**, inside the
noise band. H4 confirmed, but under a ceiling: every arm above 0.98 makes a large gain
arithmetically impossible, and a null under a ceiling is weak evidence.

**Addendum A restored the headroom without choosing a task after seeing a metric**, by running
the canonical 20-class problem over all 2,858 recordings — the dataset's standard use, never a
choice of ours. Static 0.944, speed 0.956, pressure 0.956 on both split families; mean margin
**+0.012**, positive in 23 of the 25 outer folds, Wilcoxon *p* = 3 × 10⁻⁷. So the minimap does
add something real here — and an order of magnitude less than the +0.25 of the Parkinson
cohorts. **H5 confirmed.**

The sharpest thing this cohort produced was not about minimaps. The narrow two-feature floor is
exactly 0.501, as designed; the six-feature `acquisition_nuisance` arm is **1.000** —
legitimately, because duration and sample count encode which character was written. That is the
clearest available argument for keeping the floor narrow enough that no behaviour of the writer
can move it, and for reporting the wider arm as an upper bound rather than as a floor.

### 3.8 Addendum F — what Δ actually measures, in every cohort

Registered before the run (commit `343b232`), with H8 and H9 disjoint, the thresholds written
down, and the three cohorts that can decompose into anything named in advance. Nothing was
rendered and no feature was recomputed: `V0_static_resnet18` already existed for every cohort,
and the arm runs on the confirmation splits the headline table already uses. The three shared
arms reproduce `e4_confirmation` exactly, which is the run's own consistency check.

Participant macro F1, confirmation splits:

| cohort | LPQ static | LPQ minimap | **Δ LPQ** | R18 static | R18 minimap | **Δ R18** | descriptor |
|---|---|---|---|---|---|---|---|
| ParkinsonHW, clean sub-cohort | 0.7568 | 0.8432 | **+0.086** | 0.9109 | 0.9249 | +0.014 | +0.154 |
| Zhu et al. 2025 | 0.6272 | 0.7362 | **+0.109** | 0.8926 | 0.8787 | −0.014 | +0.265 |
| DiaGraMo, 14 slots | 0.6584 | 0.6373 | −0.021 | 0.7196 | 0.7084 | −0.011 | +0.061 |
| Drotár–Dobeš | 0.7668 | 0.7771 | +0.010 | 0.8248 | 0.7619 | −0.063 | +0.058 |
| PaHaW | 0.6345 | 0.6362 | +0.002 | 0.6194 | 0.6300 | +0.011 | −0.015 |
| Character Trajectories | 0.9816 | 0.9892 | +0.008 | 0.9951 | 0.9962 | +0.001 | +0.013 |
| ParkinsonHW, full release | 0.5978 | 0.7514 | +0.154 | 0.9073 | 0.9313 | +0.024 | +0.310 |

**H8 refused on all three decisive cohorts, H9 holds on all three.** H8 needed at least +0.084
on the clean ParkinsonHW sub-cohort, +0.126 on Zhu and +0.025 on DiaGraMo. The measurements are
+0.014, −0.014 and −0.011. The largest within-backbone margin anywhere, including the two
non-decisive cohorts and the full ParkinsonHW release, is +0.024.

**What this does to the headline.** Δ as the study defines it — best minimap arm over
`lpq_static` — is two quantities added together wherever the best arm is the backbone's, which
is four of six cohorts. On the two transfers it is roughly half encoding and half descriptor:

- ParkinsonHW clean: +0.168 = **+0.086 encoding** (LPQ) + +0.154 descriptor, overlapping because
  the backbone's own minimap adds +0.014 on top;
- Zhu: +0.252 = **+0.109 encoding** (LPQ) + +0.265 descriptor, the backbone's minimap costing
  −0.014.

**The rule itself survives.** Read under LPQ alone, the ordering is unchanged: +0.086 and +0.109
where the task fixes the figure, +0.002, +0.008 and +0.010 where the shape carries the label.
What changes is the magnitude, and one cohort's position.

**Only one of the two encoding margins separates from zero**, and this has to be said plainly.
Zhu's +0.109 has CI [+0.036, +0.189], *p* = 0.006, Holm *p* = 0.018. ParkinsonHW's +0.086 has CI
[−0.002, +0.176], *p* = 0.065, Holm *p* = 0.26 — 51 participants, and the interval touches zero.
The descriptor contrasts, by comparison, are both clear: +0.154 (Holm *p* = 0.026) and +0.265
(Holm *p* = 0.0006). So the best-evidenced single quantity in this study is not the encoding
effect; it is the descriptor effect that the headline Δ had been crediting to the encoding.

**DiaGraMo loses its middle position.** Its Δ of +0.050 sat between the two groups, exactly where
the cohort that mixes both regimes should sit, and it was reported as consistent with the
ordering. Its within-descriptor margin is −0.021, which puts it with the nulls. The intermediate
position was an artefact of the baseline.

#### Two unregistered readings, flagged as such

**The descriptor advantage is not a constant.** If a pretrained backbone simply read bare traces
better than LPQ, the last column would be flat. It is +0.265 and +0.154 on the two cohorts with
the headline gains, +0.061/+0.058/+0.013 on three others, and **−0.015 on PaHaW** — the cohort
the method was first reported on. The backbone's advantage is largest exactly where Δ is largest.
The uncomfortable reading: what those two cohorts have that the others do not is a bare trace
that suits ImageNet features, and that, rather than the painted channel, is most of what Δ
measured.

**Drotár–Dobeš.** The backbone's bare trace reaches **0.8248** — above every arm reported for
that cohort (minimap 0.777, kinematic 0.783, LPQ static 0.767) — and painting a channel on it
costs **−0.063**, the largest negative margin in the study. Nothing follows: that cohort's
capture floor is 0.929, above all of it. Kept here, left out of the paper.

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
| DiaGraMo | 0.453 | 0.716 | +0.26, but its six-feature arm is **0.784** |
| Character Trajectories | 0.501 (chance by construction) | 0.998 | +0.50, and its six-feature arm is **1.000** |

Read it row by row.

- **Zhu et al.** has no capture shortcut at all. Its result is the firmest thing in this study.
- **ParkinsonHW's clean sub-cohort** clears its floor by 0.26, twice over (screening and
  confirmation). Its `hw_dataset` subset does not clear it at all, and anything published on
  that subset is suspect.
- **PaHaW** does not clear its floor. Four pipelines, including the paper's own, sit within
  0.01 of a session-clock classifier.
- **Drotár–Dobeš** is below its floor by 0.15.
- **DiaGraMo and Character Trajectories** clear the *narrow* floor comfortably and are the two
  cohorts that show why the narrow floor is the right instrument. Widen it by four descriptors
  that a writer *can* influence — sample count, duration, two more timing statistics — and it
  reaches 0.784 on DiaGraMo, above every real arm there, and 1.000 on the characters, where it
  is simply measuring how long each letter takes to write. The narrow arm is the floor; the
  wide arm is an upper bound on nuisance, and the two must not be confused.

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
shrink a whole page costs more than the colour channels gain. The non-clinical cohorts put the
same claim on a label with no disease in it at all: a skilled forgery copies the shape on
purpose and the static trace falls to chance (SVC2004, 0.491) while every dynamic encoding
rises above it; a character *is* its shape and the static trace is already at 0.98.

**But the rule failed its one controlled test.** Everything above is a regularity across seven
datasets whose instrument, population and task change together. DiaGraMo holds all of that
fixed and the registered prediction came out backwards (§3.6). The honest status of the rule is
therefore: a clean cross-cohort pattern with a mechanism control behind it, and a failed
within-cohort confirmation whose failure is itself partly explained by that cohort's nuisance
level. The ResNet18 spatial control has since been run (§3.6, addendum C) and found no margin
on that cohort for a control to remove, which is the answer to the question but not the one the
item expected.

**The backbone is better at the bare trace, not at the minimap.** This paragraph said the
opposite until addendum F measured it, and the correction matters. The jump on both transfers
— Zhu 0.736 → 0.879, ParkinsonHW 0.843 → 0.925 — looked like the backbone extracting more from
the minimap than LPQ could. It is not: the backbone reaches **0.893 and 0.911 on the bare
static trace**, before anything is painted on it, and its own minimap arm then adds −0.014 and
+0.014. LPQ is still the weak link, but what it is weak at is reading a trace, not reading a
painted channel — on a painted channel it is the only descriptor here that gains anything at
all (+0.086, +0.109). Whether that is LPQ's strength or its weakness is the open question of
§8 item 8.

**Reviewer 1's question about absolute size has a cohort-dependent answer.** Fixed physical
scale helped on DiaGraMo, is neutral-to-positive on ParkinsonHW and PaHaW, and hurts on
Drotár–Dobeš and Zhu. Letting the training data choose the geometry (addendum B) is never
worse than fixing V0 and is better on Zhu (0.879 → 0.900).

---

## 6. What changed in the package

- **Added**: `sampling.py` (the two timestamp repairs), `scaled_image.py` (fixed physical
  scale, copied from the DiaGraMo expansion), and seven readers — `data_parkinsonhw.py`,
  `data_zhu.py`, `data_drotar.py`, `data_svc2004.py`, `data_pahaw.py`, `data_diagramo.py`,
  `data_chartraj.py`.
- **Modified**: `evaluation.run_nested_cv` gained an optional `positive_label` argument whose
  default is PaHaW's `PD`, so existing callers are untouched. That is the only edit to a
  pre-existing file in `src/`; `git diff src/` shows nothing else.
- **Modified in `scripts/`**: `h3_selection_controls.py` gained an optional `task_subset`
  argument and a `run()` entry point, so Addendum B of the DiaGraMo protocol could restrict the
  spatial controls to a task set. The default reproduces the previous behaviour exactly and
  `git diff -w` on that file shows only the new argument, the `step` parameter and the moved
  function header.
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

- The cohorts where the method gains are small. 51 and 58 participants give wide intervals, and
  those gains rest on 15 to 30 participants per class. The two large cohorts here — DiaGraMo
  with 273 children and Character Trajectories with 853 recordings — are both nulls or worse
  for the method.
- Character Trajectories is a reconstruction: its released signals were differentiated,
  smoothed and temporally aligned by the original authors, so it is a directional control and
  not a measurement of raw dynamics.
- SVC2004 is a single writer-independent split with no nested repeats and no floor. It supports
  the rule; it carries no confidence interval.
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
4. ~~Reconcile DiaGraMo's local ZIP with the September 2026 run and add it as a sixth
   cohort.~~ **Done** (§3.6). It is now the cohort that falsified the study's own explanation,
   which makes the next item the priority.
5. ~~Run the spatial controls on DiaGraMo described by ResNet18.~~ **Done** (§3.6, addendum C).
   H4 fails, H5 holds weakly, and the test dissolved its own target: within the ResNet18
   descriptor there is no margin on that cohort for a control to remove. It also turned up the
   item below.
6. **Decide what to do about the acquisition-nuisance arm.** On two cohorts it beats everything
   real. Either it becomes a second reported quantity beside the narrow floor, or the protocol
   has to say why duration and sample count are part of the phenomenon in a clinical cohort and
   not a nuisance. It cannot stay unresolved in a paper that argues for floors.
7. ~~Run `resnet18_static` on the other five cohorts, and decide what Δ means.~~ **Done**
   (§3.8, addendum F). The answer was the one the item named as the bad case: the gains do not
   survive the within-descriptor baseline on any cohort, so the honest headline is **+0.086 and
   +0.109 under one descriptor**, not +0.168 and +0.252 across two. The paper now prints both
   columns and states the second in the abstract.
8. **Find out whether LPQ is unusually good at reading a painted channel or unusually bad at
   reading a bare trace.** This is what two descriptors cannot separate, and it decides how far
   the rule generalises. A third descriptor on the existing rasters would settle it — no new
   rendering, no new cohort. It needs its own addendum, because the outcome changes whether the
   paper's claim is about the encoding or about LPQ.
9. **Re-examine PaHaW under the backbone.** It is the only cohort where the backbone's bare trace
   is *worse* than LPQ's (−0.015), and it is the cohort the method was first reported on. Whether
   that is a property of its tasks, its canvas fit or its sample size is unknown.

---

## 9. The task as the unit (28 November 2026)

Addendum I, registered as commit `4c3eb0e` before `scripts/m2_task_level.py` existed. Outputs in
`runs/task_level/`. Nothing rendered, nothing fitted, no split drawn: the layer re-slices the
confirmation prediction files of addendum F, and the participant-level margin re-derived from them
reproduces the archived value in all twelve cohort-by-descriptor cells to within 5 × 10⁻⁵.

**Why the unit changed.** Addendum H hit an arithmetic ceiling — six cohorts, two on one side of the
moderator, smallest attainable permutation *p* of 1/15 = 0,067, which it reached exactly. The claim
is about a task property, the task is a unit already in the prediction files, and at task level a
participant contributes one recording per slot, so the majority-vote fusion disappears. Thirty
slots: PaHaW 8, ParkinsonHW clean 2, Zhu 2, DiaGraMo 14, Drotár–Dobeš 1, Character Trajectories 3,
fifteen figure-imposed and fifteen shape-informative.

### 9.1 The transfer is two slots

| slot | Δ_w (LPQ) | 90 % interval | outcome | MDE₈₀ |
|---|---|---|---|---|
| ParkinsonHW, static spiral | **+0,152** | [+0,070, +0,236] | **superior** | 0,142 |
| Zhu, spiral | **+0,119** | [+0,042, +0,200] | **superior** | 0,136 |
| Zhu, wave | +0,060 | [+0,004, +0,118] | inconclusive | 0,096 |
| ParkinsonHW, dynamic spiral | +0,007 | [−0,072, +0,075] | inconclusive | 0,127 |
| PaHaW, spiral | +0,016 | [−0,019, +0,050] | inconclusive | 0,058 |
| DiaGraMo, rainbow fast | −0,043 | [−0,066, −0,020] | inconclusive | 0,039 |

The two cohort-level transfers are **one slot each**. Six slots are equivalent at δ = 0,03, twenty-two
inconclusive, none inferior. Three DiaGraMo imposed slots are reliably negative without reaching
−0,03.

### 9.2 Both registered hypotheses failed

- **H14 (the task property within cohorts) failed.** Coefficient **−0,0090** against a declared
  +0,05; 3.128 of 8.008 enumerated assignments at least as extreme, exact *p* = **0,391**, attainable
  minimum 0,00012. Sign reversed from the prediction. H15 holds.
- **H16 (equivalence) failed.** Four of fifteen informative slots equivalent against a declared
  eight. H17 holds, and the reason is precision: **26 of 30 slots have an MDE₈₀ above 0,03**.

### 9.3 The three results that change how the earlier sections read

1. **Holm over the thirty leaves exactly one survivor, and it is the smallest.** The `m`/`n`
   character pair, +0,020, adjusted *p* = 0,003 — inside the band this project calls noise. The two
   superior slots do not survive (0,123 and 0,549). Magnitude without significance and significance
   without magnitude, in one table.
2. **Task-to-task variation inside a cohort exceeds cohort-to-cohort variation**: τ̂ = 0,0098 against
   0,0067, both below the median sampling SD of a single slot, 0,0164. §3.8's τ̂ = 0,031 and
   I² = 65 % were a cohort-level description that does not survive being asked at which level the
   heterogeneity lives.
3. **The two sides of the moderator differ in dispersion, not in mean.** Imposed: −0,001,
   τ̂ = 0,0212, I² = 65 %. Informative: +0,005, τ̂ = 0,0055, I² = 17 %. Imposing the figure looks
   necessary and nowhere near sufficient. Unregistered reading, flagged as such.

### 9.4 The design number

Scaling each slot's standard error by the inverse square root of *n*, resolving 0,03 at 80 % power
takes a median of **480 participants per task** over the twenty-seven clinical slots (range 256 to
1.187); seventeen would need more than twice what they have. The largest clinical cohort here has
273. For effects of this size the public corpora of this field are not instruments that can measure
them, and "no difference" on one of them is a statement about its precision.

### 9.5 Pooled, and the pre-declared sensitivity

| set | k | pooled | 95 % CI | τ̂ | I² |
|---|---|---|---|---|---|
| LPQ, all thirty | 30 | +0,000 | [−0,008, +0,009] | 0,0118 | 53 % |
| LPQ, without PaHaW | 22 | −0,000 | [−0,011, +0,011] | 0,0135 | 64 % |
| LPQ, without Drotár–Dobeš | 29 | +0,000 | [−0,009, +0,009] | 0,0122 | 55 % |
| LPQ, figure imposed | 15 | −0,001 | [−0,021, +0,019] | 0,0212 | 65 % |
| LPQ, shape informative | 15 | +0,005 | [−0,000, +0,010] | 0,0055 | 17 % |
| ResNet18, all thirty | 30 | +0,000 | [−0,000, +0,000] | 0,0000 | 0 % |

No verdict changes sign between the primary and either sensitivity set, so none is reported as
"not established". **Unregistered observation:** pooling slots weights a cohort by how many tasks it
administered, so the slot-level +0,000 and the cohort-level +0,017 are different estimands rather
than competing estimates.

### 9.6 Where it is written up

The reframed manuscript `main-transfer.tex` in the paper repository, which leads with the transfer
question and keeps the acquisition floor as an instrument. Tables `tasklevel.tex` and
`taskpooled.tex`, generated by `scripts/x3_paper_tables.py` like every other table.
