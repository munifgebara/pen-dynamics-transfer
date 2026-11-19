# Protocol — SVC2004 Task 2, fixed 2026-11-19

Reader: `src/pdhms_restart/data_svc2004.py`. Everything not stated here follows
[PROTOCOL-common.md](PROTOCOL-common.md).

**This cohort is a regression test of the reader and the renderers, not a study.** Its labels
are genuine versus skilled forgery, so no result here says anything about Parkinson's disease
or dysgraphia, and none is reported as a clinical finding.

## 1. Source and content

`SVC2004-HKUST-Task2.zip`, SHA-256
`121c6c375c61de76348a598a3988122f61b65cea29d10d39a56394a00cbdf23f`, extracted to
`data/svc2004/`. 1,600 signatures, 40 writers × 40 signatures; indices 1–20 are the writer's
genuine signatures and 21–40 are skilled forgeries of that writer. Research use only;
commercial use is forbidden by the distributor, and nothing from it is redistributed here.

Seven fields per point after the declared count — `x y timestamp button_status azimuth
altitude pressure` — **the same channel set as PaHaW**, which is the whole reason it is here.

## 2. The one reading decision

`button_status` takes the documented values 0 and 1 for 332,040 of 333,133 samples and the
undocumented values 2, 3, 4 and 5 for the remaining 1,093. Contact is defined as
`button_status == 1` exactly, and the audit counts the undocumented samples per file.
All 1,600 declared counts match, all values are finite, 516 duplicate timestamps are
collapsed and 4,329 over-long steps are broken.

## 3. What is checked

1. **Reading**: declared counts, finiteness, channel ranges, status values.
2. **Rendering**: all nine encodings render for all 1,600 signatures with no degenerate
   normalisation range and no empty image, and the contact sheets are inspected by eye.
3. **Sanity classification**: genuine vs forged with LPQ + SVM, **split by writer** with
   5-fold `GroupKFold`, so no writer appears in both training and test. Fixed grid, inner
   3-fold selection by macro F1 on the training writers.

The paper's participant-level protocol **does not apply** and is not run: here every writer
contributes recordings of both classes, so "the participant is the unit" cannot hold. Saying
so is the point — a cohort whose label is not a property of the person does not fit this
design, and forcing it would be the error.

## 4. What would count as a failure

- Any encoding failing to render, or a degenerate p05/p95 range outside the handful of
  very short signatures.
- Genuine-vs-forged macro F1 at chance for **every** encoding, which would mean the channels
  are not being read into the right slots.

A high or low number for a particular encoding is **not** interpreted. Skilled forgeries are
designed to match the static shape and to differ in dynamics, so the dynamic encodings are
expected to do better than static; if they do, that is a sign the pipeline wires the channels
correctly, nothing more.

---

# Verification-only deviation (recorded 2026-11-19, during the run)

The SVM grid of the paper was written for cohorts of 100–600 recordings. SVC2004 has 1,600,
and `SVC(kernel="linear", C=100)` on 1,280 training signatures of 768 dimensions did not
converge in any practical time with libsvm's default unbounded iteration count: one such fit
was still running after twenty minutes while the other eight encodings had finished. The
verification therefore caps the solver at 2,000,000 iterations.

The cap applies **only** to this script. No clinical cohort uses it, and none needs it — in
those the largest training set is 118 recordings. An unconverged linear SVM would be a worse
regression test than a capped one, and the quantity this script checks (does each encoding
read and render into something separable at all) is unaffected by the cap.
