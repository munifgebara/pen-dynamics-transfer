"""Regression control — PaHaW through the PDM2 pipeline, all eight tasks and T2-T4.

The paper reports, at the participant level over its literature-fixed subset T2/T3/T4:
minimap 0.6449, static trace 0.6143, kinematic attributes 0.6279, frozen ResNet18 0.6021.
This step runs the same four arms over the same cohort with **this project's** runners, on
both task sets and on both the screening and the confirmation splits.

It is not a bit-exact reproduction and does not claim to be: the project's timestamp repairs
break about two segments per recording, and the tuning design here is not the paper's
selection plan. What it does check is that the package still produces PaHaW's known
difficulty level, and that the differences between arms remain undetectable - which is the
paper's own conclusion.

    .venv/Scripts/python scripts/v2_pahaw_control.py
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import COHORTS  # noqa: E402
from h5_competitive import ARMS, run  # noqa: E402

LITERATURE_SUBSET = (2, 3, 4)


def main() -> None:
    cohort = COHORTS["pahaw"]
    run(cohort, "screening", "v2_control_t234", ARMS, LITERATURE_SUBSET)
    run(cohort, "confirmation", "v2_control_t234_confirm", ARMS, LITERATURE_SUBSET)
    run(cohort, "confirmation", "e4_confirmation", ARMS)


if __name__ == "__main__":
    main()
