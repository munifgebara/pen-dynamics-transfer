"""Step 6 — Experiment 4: the same arms on fresh splits.

Everything reported so far was screened on the splits of master seed 20261119. The project's
rule, inherited from the DiaGraMo study, is that split-to-split variation is +-0.03 macro F1
and that no gain counts until it reappears on splits that were never looked at. This step
re-runs Experiment 3 on the splits of master seed 20261219, with the two extra arms of
addendum B that let the training data choose the canvas geometry as well as the encoding.

Same participants, so this checks sensitivity to the partition, not external validity.

    .venv/Scripts/python scripts/h6_confirm.py [cohort ...]
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import resolve_cohorts  # noqa: E402
from h5_competitive import CONFIRMATION_ARMS, run  # noqa: E402


def main() -> None:
    for cohort in resolve_cohorts(sys.argv[1:]):
        if not cohort.clinical:
            print(f"skipping {cohort.name}: not a participant-level cohort")
            continue
        run(cohort, "confirmation", "e4_confirmation", CONFIRMATION_ARMS)


if __name__ == "__main__":
    main()
