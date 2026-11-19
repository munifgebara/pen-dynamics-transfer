"""Addendum D — the capture-artefact floor, measured in every cohort.

ParkinsonHW turned out to be separable from two numbers that contain no handwriting at all
(see `protocols/PROTOCOL-parkinsonhw.md`). A result that large cannot be left as a property
of one dataset: if the other cohorts have a comparable floor, their gains mean less than they
appear to; if they do not, the positive findings stand on firmer ground.

The same two arms are therefore run in every cohort, on the confirmation splits, beside the
four competitive pipelines:

* ``capture_artifact`` — median contact time step and ``log10`` of the clock origin. Neither
  can be produced by how a person writes.
* ``acquisition_nuisance`` — those two plus sample count, duration and the mean and standard
  deviation of the contact step. Duration and sample count **are** partly clinical in a
  Parkinson cohort (a slower patient produces a longer recording), so this arm is a mixture
  and is read as an upper bound, not as a floor.

    .venv/Scripts/python scripts/a4_capture_floor.py [cohort ...]
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import N_JOBS, Cohort, load_metadata, resolve_cohorts, save_json  # noqa: E402
from h5_competitive import ARMS, run  # noqa: E402


NUISANCE_NAMES = (
    "median_contact_step_ms",
    "sample_count",
    "duration_s",
    "log10_first_timestamp",
    "mean_contact_step_ms",
    "sd_contact_step_ms",
)
FLOOR_ARMS = ("capture_artifact", "acquisition_nuisance")


def descriptors(cohort: Cohort, sample) -> list[float]:
    points = cohort.load(sample)
    contact = points[:, 3] > 0
    steps = np.diff(points[:, 2])
    on_contact = steps[contact[:-1] & contact[1:]]
    if on_contact.size == 0:
        on_contact = steps
    return [
        float(np.median(on_contact)),
        float(points.shape[0]),
        float((points[-1, 2] - points[0, 2]) / 1000.0),
        float(np.log10(max(points[0, 2], 1.0))),
        float(np.mean(on_contact)),
        float(np.std(on_contact)),
    ]


def build(cohort: Cohort) -> np.ndarray:
    metadata = load_metadata(cohort)
    samples = {
        (s.subject_id, int(s.task_id)): s
        for s in cohort.reader.index_samples(cohort.root, list(cohort.tasks))
    }
    ordered = [samples[(row.subject_id, int(row.task_id))] for row in metadata.itertuples()]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=N_JOBS, batch_size=8)(
            delayed(descriptors)(cohort, sample) for sample in ordered
        )
    matrix = np.asarray(rows, dtype=np.float64)
    np.savez_compressed(cohort.features_dir() / "acquisition_nuisance.npz", features=matrix)
    return matrix


def main() -> None:
    for cohort in resolve_cohorts(sys.argv[1:]):
        if not cohort.clinical:
            continue
        started = time.perf_counter()
        matrix = build(cohort)
        constant = [
            NUISANCE_NAMES[index]
            for index in range(matrix.shape[1])
            if np.ptp(matrix[:, index]) == 0.0
        ]
        print(f"\n{cohort.name}: capture descriptors {matrix.shape}, constant: {constant or 'none'}")
        run(cohort, "confirmation", "d1_capture_floor", FLOOR_ARMS + ARMS)
        save_json(
            {
                "features": list(NUISANCE_NAMES),
                "constant_features": constant,
                "seconds": round(time.perf_counter() - started, 1),
            },
            cohort.out_dir("d1_capture_floor") / "manifest.json",
        )


if __name__ == "__main__":
    main()
