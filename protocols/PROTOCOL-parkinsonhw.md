# Protocol — ParkinsonHW (UCI 395), fixed 2026-11-19 before any model was evaluated

Cohort-specific decisions. Everything not stated here follows
[PROTOCOL-common.md](PROTOCOL-common.md). Reader: `src/pdhms_restart/data_parkinsonhw.py`.

## 1. Source and cohort

`ParkinsonHW-UCI395.zip`, SHA-256 `4181243d64c29382a0035a9bca3ebcf446079b65c70a0b343fe7975372dc92e6`,
extracted to `data/parkinsonhw395/`. One `.txt` per participant: 15 in `hw_dataset/control`,
25 in `hw_dataset/parkinson`, 37 in `new_dataset/parkinson` — 77 participants, 62 PD and 15
controls, which is what the UCI page declares.

**Participants kept:** those with at least one retained test block (see §3). That is **76
participants, 61 PD / 15 H, 148 recordings**. The one participant dropped is a PD case whose
file contains only test block 2.

**Label:** source directory. `PD` is positive, `H` negative. The distribution carries no
within-cohort demographic table, so no covariate adjustment is possible and none is claimed.

**The earlier UCI edition 358 is excluded.** Thirty-five of its forty files are byte-identical
to files of edition 395 (verified by SHA-256) and the other five are variants of controls
C_0001, C_0002, C_0005, C_0006 and C_0007. Including it would add no participant and would
count five twice.

**Participant identity is assumed to be file identity.** The distribution gives no
participant key across files; two files are treated as two people. If that assumption is
wrong the folds leak, so it is stated rather than hidden.

## 2. Channels, and what this cohort does not have

The distributed `readme.txt` is the only dictionary: `X ; Y; Z; Pressure; GripAngle;
Timestamp; Test ID`. Measured over all 202 blocks: sampling period 7–10 ms, pressure on
~1024 levels, GripAngle 0–3580, Z 0–1023 but zero in ~95 % of samples.

| internal column | source | note |
|---|---|---|
| `y` | −`Y` | negated, see common protocol §4 |
| `x` | `X` | |
| `timestamp` | `Timestamp` | milliseconds |
| `state` | constant 1 | **no contact flag exists**; see below |
| `azimuth` | constant 0 | **no azimuth exists**; azimuth encodings forbidden |
| `altitude` | `GripAngle` | a storage slot, **not** a claim that this is pen altitude |
| `pressure` | `Pressure` | |

**Contact.** Every stored sample is treated as pen-down. The note in `docs/03-bases.md`
proposed positive pressure as a contact proxy; the audit refutes it for this cohort —
in test blocks 0 and 1 pressure is strictly positive in **every** sample of **every**
participant, so the proxy would mark nothing. Stroke breaks therefore come only from the
time-step rule of the common protocol, which fires 86 times across the 148 retained
recordings and removes every non-positive and over-long step.

**GripAngle** is carried as an ordinary per-segment scalar and its encoding is written **G**,
never A. Nothing in this study interprets its physical meaning; it is included because the
method's question is whether *a* dynamic channel localised on the trace helps, and this is
the third channel the cohort offers.

**Z is discarded**: zero in ~95 % of samples and undocumented.

## 3. Tasks

`Test ID` is the task variable.

| slot | Test ID | task | recordings |
|---|---|---|---|
| 1 | 0 | static spiral (trace the printed pattern) | 76 |
| 2 | 1 | dynamic spiral (pattern blinks) | 72 |
| — | 2 | circular motion | **excluded** |

**Test block 2 is excluded**, decided from the audit and before any model: its pressure is
identically zero for whole blocks in 23 of the 54 participants that have it, which cannot
describe a pen pressing on a surface; it is present for only 54 of 77 participants; and the
readme describes it as circling around a point rather than writing. Keeping it would mean
rendering a pressure channel that is constant zero for half the cohort.

## 4. Encodings

The channels permit five of the nine: **static, S, P, G, SPG**. There is exactly one triple
because there are exactly three signals. No pair encodings are evaluated — the paper
evaluates singles and triples, and adding pairs here would widen the family for no stated
reason.

## 5. Experiments

E1–E4 of the common protocol, with:

- E1 family: S, P, G, SPG each against static, at the recording-mean and the participant
  endpoint. Holm within each endpoint, four contrasts each.
- E2 selection policies: `static` (reference) and `auth4` (choose among S, P, G, SPG inside
  the training participants).
- E3 arms: LPQ static, LPQ training-selected, 83 kinematic/pressure attributes + SVM, frozen
  ResNet18 + logistic. Participant endpoint over both tasks. Six pairwise contrasts, Holm.
- Geometry arms V0 (primary) and V3. For V3 the per-task physical scale is computed over the
  recordings of that slot; the spirals are drawn on a printed template, so absolute size
  should vary little and V3 is expected to be close to V0. That expectation is written down
  here so that a surprise is visible as a surprise.

## 6. Reference points, not like-for-like comparisons

The literature on this dataset reports high accuracies (for example the reuse study at
<https://pmc.ncbi.nlm.nih.gov/articles/PMC8533717/>). Those use different cohorts filters,
different folds and in several cases selection on test scores. Nothing here is tuned to match
them, and no claim of beating them is made from this design.

---

# Addendum A — acquisition-source control (fixed 2026-11-19, after E1, before the control was run)

E1 found the two strongest contrasts of this cohort in the **GripAngle** channel: G beats
static by 0.139 participant macro F1 (Holm *p* = 0.045) and SPG by 0.153. Before that is
reported as a property of Parkinson's disease, the obvious alternative explanation has to be
measured, not argued away.

**The alternative explanation.** The 61 PD participants come from two directories,
`hw_dataset/parkinson` (24 in the cohort) and `new_dataset/parkinson` (37), while all 15
controls come from `hw_dataset/control`. If the two PD directories are two acquisition
sessions or setups, then any channel that drifts between setups — a grip angle sensor above
all — can separate `new_dataset` from `hw_dataset`, and a classifier can reach the label
through acquisition rather than through disease. This is the same hazard DiaGraMo's site
control was written for.

**Two checks, declared before either was computed.**

* **A1 — can the representation predict the source directory *within* the PD class?** Each
  encoding, the same nested design, label `new_dataset` versus `hw_dataset`, PD participants
  only (37 vs 24). A representation that predicts the source well is carrying acquisition
  information. Reported as macro F1 with interval, per encoding and geometry.
* **A2 — does the PD/H result survive inside one source?** The whole of E1 repeated on the
  `hw_dataset` subcohort alone (24 PD + 15 H in slot 1, fewer in slot 2), where every
  participant came from the same directory. Splits rebuilt for that subcohort with the same
  screening seed.

**How the answer will be read, written down now so it cannot be chosen afterwards.**

- A1 near chance and A2 preserving the ranking → the GripAngle result stands as a cohort
  result, with its small *n* caveat.
- A1 well above chance **and** A2 collapsing → the E1 result is reported as **confounded with
  acquisition**, and no clinical reading of it is offered.
- A1 above chance but A2 preserving the ranking → reported as *partially confounded*: the
  channel carries acquisition information, and the within-source estimate is the one quoted.

With 24 PD and 15 controls, A2 has very little power. A drop in A2 is therefore read as
*uninformative* unless it is larger than the width of its own interval; absence of evidence
inside one source is not evidence of confounding, and the opposite error — reading a
preserved ranking in a 39-participant subcohort as proof of no confounding — is just as bad.
Both readings are stated, and the limitation is carried into the report either way.

---

# Addendum B — the nuisance-only classifier (fixed 2026-11-19, after A1/A2, before B1 was run)

Addendum A's first check did not come back "above chance". It came back **perfect**: the 83
kinematic/pressure attributes separate `new_dataset` from `hw_dataset` among PD participants
with macro F1 = 1.000, and every minimap representation predicts the directory at 0.66–0.79.
Inspecting the raw clock explains why in one line:

| group | recordings | median contact time step |
|---|---|---|
| `hw_dataset/control` | 30 | **7 ms** (28) / 9 ms (2) |
| `hw_dataset/parkinson` | 50 | **9 ms** (50) |
| `new_dataset/parkinson` | 68 | **7 ms** (68) |

The PD recordings of `hw_dataset` were sampled at ≈111 Hz and everything else at ≈143 Hz.
That is an acquisition marker, and inside `hw_dataset` it is **almost collinear with the
diagnosis** — which means A2, intended as the clean within-source control, is in fact the
*more* confounded of the two analyses, not the less. The pre-declared reading of A1/A2 in
addendum A assumed A2 would be the clean comparison; that assumption is now known to be
wrong, and this addendum replaces it rather than quietly reinterpreting the old one.

## B1 — how much of each arm is reachable from acquisition alone?

A deliberately stupid classifier is run through the identical protocol (same folds, same
nested tuning, same fusion, same statistics) on a feature vector that contains **no
handwriting**, only per-recording acquisition nuisance:

1. median contact time step (ms),
2. number of stored samples,
3. recording duration (s),
4. `log10` of the first timestamp — the clock origin, a pure session artefact,
5. mean contact time step and its standard deviation.

Run on three cohorts: the full 76 participants, `hw_dataset` alone (40), and
`new_dataset` + controls (51, the subset where the sampling period does **not** separate the
classes). Reported beside the real arms.

**How this is read, written before it was run.** The nuisance arm's score is a floor for how
much of any arm can be attributed to acquisition. If the nuisance classifier reaches a score
close to an arm's, that arm is not evidence about handwriting in this cohort, whatever its
interval. If the nuisance arm is near chance in a sub-cohort while the real arms are not,
the comparison inside that sub-cohort is the one worth quoting.

Whatever the outcome, the full-cohort ParkinsonHW numbers already reported in E1–E4 are
**not** to be quoted as clinical performance. They stay in the record as what the paper's
pipeline produces on this dataset as distributed, with this addendum attached.

---

# Addendum C — separating pure artefact from genuine slowness (fixed 2026-11-19, after B1)

B1's nuisance vector is not pure nuisance. Two of its six entries — recording **duration**
and **sample count** — are legitimate consequences of bradykinesia: a patient who draws more
slowly produces a longer, denser recording. Reading B1's floor as "all acquisition" would
therefore understate the real arms, which is the opposite error to the one addendum B was
written to avoid.

**C1** repeats B1 with a two-number arm that cannot plausibly be a symptom:

1. median contact time step in ms — the device's sampling period;
2. `log10` of the first timestamp — the clock origin when the session started.

Neither can be produced by how a person writes. Whatever this arm reaches is the part of a
score attributable to pure capture artefact, and the sub-cohort where it falls to chance is
the one in which a handwriting claim can be made at all.
