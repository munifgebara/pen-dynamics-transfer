"""Addendum O — the spatial controls where the paper reports its result.

The controls of step E2 ran on the screening partition and, on ParkinsonHW, on the full release,
whose sampling period separates the classes. Every other ParkinsonHW number in the paper comes from
the `new_dataset` PD plus controls sub-cohort on the confirmation splits. This step runs the same
four arms there, so the mechanism evidence and the effect it explains finally come from one cohort
and one partition.

Nothing about the rendering, the features, the selection rule or the tuning folds changes: the only
difference is which participants are in the splits and which design built them. H26 and the three
ways it can fail are declared in addendum O, committed before this ran.

    .venv/Scripts/python scripts/a5_clean_controls.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a1_parkinsonhw_source import SOURCE_POSITIVE, annotated_metadata  # noqa: E402
from common import COHORTS, CONFIRMATION, save_json  # noqa: E402
from h3_selection_controls import run  # noqa: E402

from pdhms_restart.evaluation import build_splits  # noqa: E402

COHORT = COHORTS["parkinsonhw"]
STEP = "c3_clean_controls"


def main() -> None:
    metadata = annotated_metadata()
    keep = np.flatnonzero(
        (metadata.source_dir.to_numpy() == SOURCE_POSITIVE)
        | (metadata.label.to_numpy() == COHORT.negative_label)
    )
    frame = metadata.iloc[keep].reset_index(drop=True)
    participants = frame.drop_duplicates("subject_id")
    print(
        f"clean sub-cohort: {len(frame)} recordings, {frame.subject_id.nunique()} participants, "
        f"{participants.label.value_counts().to_dict()}"
    )
    splits = build_splits(
        frame,
        repeats=CONFIRMATION["repeats"],
        outer_folds=CONFIRMATION["outer_folds"],
        inner_folds=CONFIRMATION["inner_folds"],
        master_seed=CONFIRMATION["master_seed"],
    )
    save_json(splits, COHORT.out_dir("splits") / "clean_confirmation.json")
    run(COHORT, step=STEP, splits=splits)


if __name__ == "__main__":
    main()
