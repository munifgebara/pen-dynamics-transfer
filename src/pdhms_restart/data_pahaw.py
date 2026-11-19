"""PaHaW under the PDM2 reader contract.

The package's original `data.py` **is** the PaHaW reader and is left untouched, so that it
keeps reproducing the published results exactly. This module is a thin adapter that gives it
the same surface as the cohort readers added in this project — a ``tasks`` filter, the two
timestamp repairs of :mod:`pdhms_restart.sampling`, and the audit columns the runners expect
— so that PaHaW can be run through the *identical* PDM2 pipeline and sit in the same results
table as the new cohorts.

Two consequences to keep in mind when reading a PaHaW row produced through this module:

* it is **not** a bit-exact reproduction of the paper's numbers. The repairs break 1,232
  segments across the 597 recordings (about two per recording, almost all of them in-air),
  and the tuning design of this project's runners is not the paper's selection plan.
* it **is** the right thing to compare the new cohorts against, because every cohort then
  passes through the same folds, the same tuning, the same fusion and the same statistics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import data as pahaw
from .data import Sample, read_labels, sha256_file  # noqa: F401  (re-exported)
from .sampling import repair


POSITIVE_LABEL = "PD"
NEGATIVE_LABEL = "H"
LABEL_NAMES = {POSITIVE_LABEL: "Parkinson disease", NEGATIVE_LABEL: "control"}

COLUMNS = pahaw.COLUMNS
TASK_NAMES = {
    1: "archimedean-spiral",
    2: "letter-l",
    3: "syllable-le",
    4: "word-les",
    5: "word-lepog",
    6: "word-porovnat",
    7: "word-nepopadnout",
    8: "sentence",
}


def index_samples(dataset_root: Path, tasks: list[int] | None = None) -> list[Sample]:
    """Every PaHaW recording, optionally restricted to a task subset."""

    samples = pahaw.index_samples(dataset_root)
    if tasks is not None:
        samples = [sample for sample in samples if sample.task_id in tasks]
    return samples


def load_svc(path: Path) -> tuple[int, np.ndarray]:
    """Declared point count and the repaired recording in the internal column order."""

    declared, points = pahaw.load_svc(path)
    repaired, _ = repair(points)
    return declared, repaired


def audit_samples(samples: list[Sample], dataset_root: Path) -> pd.DataFrame:
    """The original audit plus the two repair counters the PDM2 runners report."""

    rows = []
    for sample in samples:
        declared, points = pahaw.load_svc(sample.path)
        repaired, counts = repair(points)
        deltas = np.diff(repaired[:, 2])
        surface_points = repaired[:, 3] > 0
        surface_segments = surface_points[:-1] & surface_points[1:]
        surface_deltas = deltas[surface_segments]
        rows.append(
            {
                "subject_id": sample.subject_id,
                "task_id": sample.task_id,
                "repetition_id": sample.repetition_id,
                "label": sample.label,
                "relative_path": sample.path.relative_to(dataset_root).as_posix(),
                "declared_points": declared,
                "observed_points": int(points.shape[0]),
                "count_matches": declared == int(points.shape[0]),
                "finite": bool(np.all(np.isfinite(points))),
                "state_values_valid": bool(np.all(np.isin(points[:, 3], (0.0, 1.0)))),
                "duplicate_timestamps_removed": counts["duplicate_timestamps_removed"],
                "gap_breaks_inserted": counts["gap_breaks_inserted"],
                "negative_timestamp_steps": int(np.count_nonzero(surface_deltas < 0)),
                "zero_timestamp_steps": int(np.count_nonzero(surface_deltas == 0)),
                "surface_points": int(np.count_nonzero(surface_points)),
                "surface_segments": int(np.count_nonzero(surface_segments)),
                "sha256": sha256_file(sample.path),
            }
        )
    return pd.DataFrame(rows).sort_values(["task_id", "subject_id"])
