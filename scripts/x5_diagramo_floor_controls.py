"""Addendum B of `protocols/PROTOCOL-diagramo.md` — the two runs §8 scheduled but never executed.

§8 declares that the three task sets are reported for E3, E4 *and the floor*, and H3 is stated
over the two task sets. The floor and the spatial controls were nonetheless run on `all14` only.
This script closes that gap and adds nothing: same seeds, same control rendering, same selection
procedure, same folds, restricted to the task slots of each set.

    .venv/Scripts/python scripts/x5_diagramo_floor_controls.py
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import COHORTS, DIAGRAMO_TASK_SETS  # noqa: E402
from a4_capture_floor import FLOOR_ARMS  # noqa: E402
from h3_selection_controls import run as controls_run  # noqa: E402
from h5_competitive import ARMS, run as competitive_run  # noqa: E402


def main() -> None:
    cohort = COHORTS["diagramo"]
    for name, slots in DIAGRAMO_TASK_SETS.items():
        if name == "all14":
            continue  # already run by a4_capture_floor and h3_selection_controls
        competitive_run(
            cohort, "confirmation", f"d1_floor_{name}", FLOOR_ARMS + ARMS, task_subset=slots
        )
        controls_run(cohort, f"e2_{name}", task_subset=slots)


if __name__ == "__main__":
    main()
