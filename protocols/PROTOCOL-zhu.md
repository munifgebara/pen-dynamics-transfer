# Protocol — Zhu et al. (2025) smartphone drawing, fixed 2026-11-19 before any model was evaluated

Cohort-specific decisions. Everything not stated here follows
[PROTOCOL-common.md](PROTOCOL-common.md). Reader: `src/pdhms_restart/data_zhu.py`.

The reason this cohort is in the study: it is the only one where the **instrument changes
completely** — a finger on a phone screen instead of a pen on a tablet — while the disease
stays the same. It tests whether the trace survives the change of instrument.

## 1. Source and cohort

`Zhu-2025-Parkinson-desenho-smartphone.zip`, SHA-256
`51c2d5c8fdb28d0e1085854aab492f3bafe0c2fc66b808d052ce32617672e906`, extracted to
`data/zhu2025/`. Supplement S2 of <https://doi.org/10.1371/journal.pone.0327733>.

- **58 participants, 28 PD / 30 controls, 116 recordings**, exactly as the supplement's
  `data description.docx` states (participants 1–28 PD, 29–58 healthy).
- Label from the file name (`PD` / `HC`): `PD` positive, `H` negative.
- No participant is excluded. Every file parses, every recording has at least 166 contact
  segments.

## 2. Channels

Nine comma-separated columns: `x, y, timestamp, vx, vy, ax, ay, jx, jy`; timestamps start at
zero in milliseconds; coordinates are screen pixels with `x_dpi = 403.411`,
`y_dpi = 401.594`. Sampling is ~60 Hz (median step 17 ms).

**Only the first three columns are read.** The authors' own velocity, acceleration and jerk
columns are deliberately ignored: the method derives speed from position and time itself, and
substituting someone else's derivative would change what the encoding means and would make
the comparison with the other cohorts incoherent.

| internal column | source |
|---|---|
| `y` | `y` — **not** negated; Android screen coordinates already increase downward |
| `x` | `x` |
| `timestamp` | `timestamp` (ms) |
| `state` | constant 1 — a touch sample exists only while the finger is on the glass |
| `azimuth`, `altitude`, `pressure` | constant 0 — **these channels do not exist** |

Repairs fired rarely: 10 duplicate timestamps collapsed, 4 over-long steps broken, across all
116 recordings.

## 3. Tasks

| slot | file tag | task | recordings |
|---|---|---|---|
| 1 | `SPIR` | spiral | 58 |
| 2 | `WAVE` | wave | 58 |

Every participant has both, so the majority vote over two tasks ties often; ties go to the
positive class, as the common protocol fixes.

## 4. Encodings

Only two are possible: **static** and **S**. A cohort with no pressure and no pen angles
cannot be asked the paper's full question, and this protocol does not pretend otherwise. What
it can answer is the single contrast that matters most: *does colouring the trace by speed
beat the bare trace?*

## 5. Experiments

- **E1**: static vs S, both endpoints. One contrast per endpoint — no multiplicity problem,
  and no Holm family to hide behind either.
- **E2**: training-only selection is vacuous with two encodings and is **not run**; the
  spatial controls are run on S, because with one dynamic channel the question "does the gain
  come from where the signal sits" is clean.
- **E3**: LPQ static, LPQ S, kinematic attributes + SVM, frozen ResNet18 + logistic. The
  kinematic extractor's pressure-derived attributes are constant here, which is reported
  rather than patched: a cohort without pressure gives a weaker kinematic baseline, and that
  is part of the finding.
- **E4**: confirmation of whichever arm leads, on the fresh splits.
- Geometry arms V0 (primary) and V3. Physical scale is genuinely available here through the
  screen DPI, so V3 uses millimetres.

## 6. The thing to keep in mind when reading the result

With 58 participants, a 5 × 5 participant-stratified design puts 11–12 participants in each
test fold. Intervals will be wide. The protocol's 0.03 stop rule and the confirmation on
fresh seeds exist precisely for a cohort this small, and a difference that does not clear
both is reported as no detectable difference.
