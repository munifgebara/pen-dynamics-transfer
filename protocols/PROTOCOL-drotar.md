# Protocol — Drotár–Dobeš dysgraphia, fixed 2026-11-19 before any model was evaluated

Cohort-specific decisions. Everything not stated here follows
[PROTOCOL-common.md](PROTOCOL-common.md). Reader: `src/pdhms_restart/data_drotar.py`.

This is the **only cohort added in this project that carries every channel the nine encodings
need**, so it is the one that can answer the paper's question in full outside PaHaW.

## 1. Source and cohort

`Drotar-Dobes-Dysgraphia.zip`, SHA-256
`75173fb7c0fed5a42b962d046d03f0570ee484e368b0c938f77b81dfaa0e349a`, extracted to
`data/drotar/`; its inner `dataSciRep_public.zip` extracted to `data/drotar/raw/`. Data of
Drotár & Dobeš, *Dysgraphia detection through machine learning*, Sci Rep 10, 21541 (2020).

- Labels from `data2_SciRep_pub.xlsx`, column `diag`: `DYSGR` → **DYS** (positive),
  `0` → **TD** (negative). 120 participants, **57 DYS / 63 TD** — the counts the paper states.
- One recording per participant after dropping `user00135/…hw00001.svc`, which declares zero
  points and contains no data. That leaves **120 recordings, one per participant**.
- No participant is excluded on any quality criterion. The audit reports counts, finiteness
  and state validity; all 120 pass.

## 2. Channels

Seven columns after the declared count: `x y timestamp pen_status azimuth altitude pressure`,
sampled at ~125 Hz, azimuth over the full circle in tenths of a degree (0–3460), altitude in
tenths of a degree (390–900), pressure on 1024 levels, **explicit contact flag**. Mapping to
the internal order is the identity apart from the `x`/`y` swap and the negation of `y`.

Verified before rendering: 2,176,419 samples, all finite, `pen_status ∈ {0, 1}` everywhere,
no duplicate timestamps, 2,432 over-long steps broken by the common rule, azimuth zero in
1,134 of 1,410,869 contact samples (0.08 %, left as recorded), altitude never zero on contact.

## 3. Tasks — the decision that shapes this cohort

A raw recording spans **several elicited tasks** (repeated letters `l`, syllables `le`, the
word `leto`, two more words, and the sentence *V lete bude teplo a sucho*), and the published
files carry **no task boundaries**. `docs/03-bases.md` records this as the blocker for the
per-task protocol.

**Decision: each recording is treated as one whole, task slot 1.** Consequences, accepted in
advance:

- There is no per-task comparison and no task fusion for this cohort; the participant
  endpoint equals the recording endpoint.
- Fitting a multi-line page to a square canvas shrinks strokes severely, exactly as dictation
  and copy did on DiaGraMo. This is the known cost of the paper's canvas rule on wide
  material, and it is why the V3 geometry arm matters more here than elsewhere.
- Segmenting the lines is clearly feasible — the rendered images show eight well-separated
  rows — but it is a study of its own and selecting a segmentation after seeing a result
  would be the kind of in-test choice this project exists to avoid. It is left as declared
  future work, not quietly done here.

## 4. Encodings

All nine: **static, S, P, A, Z, SPA, SPZ, SAZ, PAZ**.

## 5. Experiments

E1–E4 of the common protocol, with:

- E1 family: eight dynamic encodings against static. One endpoint only (participant =
  recording), Holm over eight contrasts.
- E2 policies: `static`, `auth9` (choose among all eight dynamic encodings inside training),
  `auth8` as in the paper. Spatial controls: circular shift and joint permutation of the
  signals along the stroke, seeds 20261122–20261124. **This is the sharpest test available
  to this project**: on PaHaW the controls hurt, on DiaGraMo they did not. A third cohort
  splits that tie.
- E3 arms as declared in common §8.
- Geometry arms V0 (primary) and V3, the latter with px/unit = 472 / p99 of the larger
  contact extent over all 120 recordings.

## 6. Reference point, not a like-for-like comparison

Drotár & Dobeš report ~80 % accuracy with handcrafted features and an ensemble on this
cohort. Their features, folds and selection differ from ours; the number is context only.
No arm here is tuned towards it.
