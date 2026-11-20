"""The DiaGraMo task-set contrast: graphomotor figures against writing.

The study's explanation of where pseudodynamic minimaps help is that they help when the label is
not already in the shape. Every other cohort tests that across datasets, where acquisition,
population and task all change together. DiaGraMo tests it **inside one cohort**: the same
children, the same tablet, the same session produce ten tasks whose target figure is imposed by
the instruction and four whose produced shape is chosen by the child.

Runs the four competitive arms on each declared task set, on both the screening and the
confirmation splits, so the contrast of §3 of `protocols/PROTOCOL-diagramo.md` can be read with
the same fusion and the same folds as everything else.

    .venv/Scripts/python scripts/x2_diagramo_tasksets.py
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import COHORTS, DIAGRAMO_TASK_SETS  # noqa: E402
from h5_competitive import ARMS, CONFIRMATION_ARMS, run  # noqa: E402


def main() -> None:
    cohort = COHORTS["diagramo"]
    for name, slots in DIAGRAMO_TASK_SETS.items():
        if name == "all14":
            continue  # already covered by h5/h6 on the full task set
        run(cohort, "screening", f"e3_{name}", ARMS, task_subset=slots)
        run(cohort, "confirmation", f"e4_{name}", CONFIRMATION_ARMS, task_subset=slots)


if __name__ == "__main__":
    main()
