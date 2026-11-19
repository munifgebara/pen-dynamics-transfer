"""Addendum C2 — confirmation of the only defensible ParkinsonHW sub-cohort.

Addendum B1/C1 showed that the sampling period separates `hw_dataset` PD recordings from
everything else, and that inside `hw_dataset` a two-number capture-artefact classifier beats
every real arm. The one sub-cohort where that marker does not separate the classes is
`new_dataset` PD (36) plus the controls (15). This step re-runs it on the **confirmation**
splits of master seed 20261219, beside both artefact floors.

    .venv/Scripts/python scripts/a3_parkinsonhw_clean.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a1_parkinsonhw_source import SOURCE_POSITIVE, annotated_metadata, evaluate  # noqa: E402
from common import COHORTS, CONFIRMATION  # noqa: E402

COHORT = COHORTS["parkinsonhw"]


def main() -> None:
    metadata = annotated_metadata()
    rows = np.flatnonzero(
        (metadata.source_dir.to_numpy() == SOURCE_POSITIVE)
        | (metadata.label.to_numpy() == COHORT.negative_label)
    )
    evaluate(
        metadata,
        rows,
        "label",
        COHORT.positive_label,
        [
            "capture_artifact",
            "acquisition_nuisance",
            "lpq_static",
            "lpq_selected",
            "kinematic83",
            "resnet18_selected",
        ],
        COHORT.out_dir("c2_clean_confirmation"),
        "C2 new_dataset PD + controls, confirmation splits",
        design=CONFIRMATION,
    )


if __name__ == "__main__":
    main()
