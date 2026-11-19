"""Addendum B1 — how much of ParkinsonHW is reachable from acquisition alone?

A classifier that sees no handwriting at all: six per-recording numbers describing how the
file was captured (sampling period, sample count, duration, clock origin). It goes through
the identical protocol — same folds, same nested tuning, same majority fusion, same bootstrap
— beside the real arms, on three sub-cohorts.

Its score is a floor on how much of any arm can be explained by acquisition rather than by
the writing. See `protocols/PROTOCOL-parkinsonhw.md`, addendum B.

    .venv/Scripts/python scripts/a2_parkinsonhw_nuisance.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a1_parkinsonhw_source import SOURCE_NEGATIVE, SOURCE_POSITIVE, annotated_metadata, evaluate  # noqa: E402
from common import COHORTS, save_json  # noqa: E402


COHORT = COHORTS["parkinsonhw"]
NUISANCE_NAMES = (
    "median_contact_step_ms",
    "sample_count",
    "duration_s",
    "log10_first_timestamp",
    "mean_contact_step_ms",
    "sd_contact_step_ms",
)


def nuisance_matrix(metadata: pd.DataFrame) -> np.ndarray:
    """Six acquisition descriptors per recording, aligned with the metadata rows."""

    samples = {
        (s.subject_id, int(s.task_id)): s
        for s in COHORT.reader.index_samples(COHORT.root, list(COHORT.tasks))
    }
    rows = []
    for record in metadata.itertuples():
        points = COHORT.load(samples[(record.subject_id, int(record.task_id))])
        contact = points[:, 3] > 0
        steps = np.diff(points[:, 2])
        on_contact = steps[contact[:-1] & contact[1:]]
        rows.append(
            [
                float(np.median(on_contact)),
                float(points.shape[0]),
                float((points[-1, 2] - points[0, 2]) / 1000.0),
                float(np.log10(max(points[0, 2], 1.0))),
                float(np.mean(on_contact)),
                float(np.std(on_contact)),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def main() -> None:
    started = time.perf_counter()
    metadata = annotated_metadata()
    matrix = nuisance_matrix(metadata)
    np.savez_compressed(COHORT.features_dir() / "acquisition_nuisance.npz", features=matrix)
    print(f"acquisition nuisance features {matrix.shape}: {', '.join(NUISANCE_NAMES)}")

    subcohorts = {
        "b1_full": (
            np.arange(len(metadata)),
            "B1 full cohort (76 participants)",
        ),
        "b1_hw_dataset": (
            np.flatnonzero(metadata.source_dir.to_numpy() == SOURCE_NEGATIVE),
            "B1 hw_dataset only (40 participants)",
        ),
        "b1_new_plus_controls": (
            np.flatnonzero(
                (metadata.source_dir.to_numpy() == SOURCE_POSITIVE)
                | (metadata.label.to_numpy() == COHORT.negative_label)
            ),
            "B1 new_dataset PD + controls (sampling period does not separate the classes)",
        ),
    }
    arms = [
        "capture_artifact",
        "acquisition_nuisance",
        "lpq_static",
        "lpq_selected",
        "kinematic83",
        "resnet18_selected",
    ]
    results = {}
    for step, (rows, title) in subcohorts.items():
        summary = evaluate(
            metadata, rows, "label", COHORT.positive_label, arms, COHORT.out_dir(step), title
        )
        results[step] = dict(zip(summary.arm, summary.participant_macro_f1.round(4)))

    save_json(
        {
            "nuisance_features": list(NUISANCE_NAMES),
            "participant_macro_f1": results,
            "seconds": round(time.perf_counter() - started, 1),
        },
        COHORT.out_dir("b1_full") / "addendum_b_manifest.json",
    )


if __name__ == "__main__":
    main()
