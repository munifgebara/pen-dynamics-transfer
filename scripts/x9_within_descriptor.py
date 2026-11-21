"""Addendum F — the bare trace under the same descriptor, in every cohort.

The study's headline quantity is Δ: the best minimap arm minus ``lpq_static``, the bare trace
described by LPQ. Where the best minimap arm is ``resnet18_selected``, that single number adds
a change of painted channel to a change of descriptor. This step adds the missing arm,
``resnet18_static`` — the bare trace under the frozen backbone and the same logistic grid the
backbone's minimap arm uses — so the two can be separated instead of inferred.

Four arms, on the confirmation splits already built for each cohort (master seed 20261219), so
no new partition enters the study. Nothing is rendered and no feature is recomputed:
``V0_static_resnet18`` was built for every cohort by ``h4_baseline_features.py`` in the same
pass as the minimap embeddings. The clean ParkinsonHW sub-cohort runs through the evaluator of
addendum C2, on the same confirmation design, with the new arm added.

H8, H9, the decisive cohorts and the stop rule are registered in
``protocols/PROTOCOL-common.md``, addendum F, committed before this ran.

    .venv/Scripts/python scripts/x9_within_descriptor.py [cohort ...]
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a1_parkinsonhw_source import SOURCE_POSITIVE, annotated_metadata, evaluate  # noqa: E402
from common import COHORTS, CONFIRMATION, RUNS, Cohort, resolve_cohorts, save_json  # noqa: E402
from h5_competitive import run as competitive_run  # noqa: E402

#: Both descriptors, each with its own bare-trace baseline beside its own minimap arm. The
#: pairing is the point: a margin is only a margin against the same descriptor.
ARMS = ("lpq_static", "lpq_selected", "resnet18_static", "resnet18_selected")

STEP = "f1_within_descriptor"
CLEAN_STEP = "f1_within_descriptor_clean"


def decomposition(summary: pd.DataFrame) -> dict:
    """Split the reported margin into the part each descriptor accounts for."""

    score = dict(zip(summary.arm, summary.participant_macro_f1.astype(float), strict=True))
    best = max(("lpq_selected", "resnet18_selected"), key=lambda arm: score[arm])
    return {
        "scores": {arm: round(score[arm], 4) for arm in ARMS},
        "best_minimap_arm": best,
        # Δ as the paper defines it: best minimap arm over the LPQ bare trace.
        "delta_reported": round(score[best] - score["lpq_static"], 4),
        "within_lpq": round(score["lpq_selected"] - score["lpq_static"], 4),
        "within_resnet18": round(score["resnet18_selected"] - score["resnet18_static"], 4),
        # The same bare trace, read by the two descriptors: the descriptor change on its own.
        "descriptor_on_static": round(score["resnet18_static"] - score["lpq_static"], 4),
    }


def contrast_rows(out: Path) -> pd.DataFrame:
    """The two within-descriptor contrasts, at the participant endpoint."""

    frame = pd.read_csv(out / "contrasts.csv")
    wanted = {"lpq_static - lpq_selected", "resnet18_static - resnet18_selected",
              "lpq_static - resnet18_static"}
    return frame[(frame.endpoint == "participant") & frame.contrast.isin(wanted)]


def report(name: str, out: Path, summary: pd.DataFrame) -> dict:
    values = decomposition(summary)
    print(f"\n--- {name}: decomposition of the reported margin")
    for key, value in values.items():
        print(f"    {key}: {value}")
    print(contrast_rows(out).round(4).to_string(index=False))
    save_json(values, out / "decomposition.json")
    return values


def clean_sub_cohort() -> tuple[Path, pd.DataFrame]:
    """ParkinsonHW restricted to new_dataset PD plus the controls, as addendum C2 declared."""

    cohort = COHORTS["parkinsonhw"]
    metadata = annotated_metadata()
    rows = np.flatnonzero(
        (metadata.source_dir.to_numpy() == SOURCE_POSITIVE)
        | (metadata.label.to_numpy() == cohort.negative_label)
    )
    out = cohort.out_dir(CLEAN_STEP)
    summary = evaluate(
        metadata,
        rows,
        "label",
        cohort.positive_label,
        list(ARMS),
        out,
        "F1 new_dataset PD + controls, confirmation splits, within-descriptor arms",
        design=CONFIRMATION,
    )
    return out, summary


def main() -> None:
    started = time.perf_counter()
    found: dict[str, dict] = {}
    for cohort in resolve_cohorts(sys.argv[1:]):
        if not cohort.clinical:
            print(f"skipping {cohort.name}: not a participant-level cohort")
            continue
        competitive_run(cohort, "confirmation", STEP, ARMS)
        out = cohort.out_dir(STEP)
        found[cohort.name] = report(cohort.name, out, pd.read_csv(out / "summary.csv"))
        if cohort.name == "parkinsonhw":
            clean_out, clean_summary = clean_sub_cohort()
            found["parkinsonhw_clean"] = report(
                "parkinsonhw_clean", clean_out, clean_summary
            )

    print("\n=== addendum F, every cohort run here")
    table = pd.DataFrame(found).T[
        ["delta_reported", "within_lpq", "within_resnet18", "descriptor_on_static",
         "best_minimap_arm"]
    ]
    print(table.to_string())
    save_json(
        {"arms": list(ARMS), "splits": "confirmation", "cohorts": found,
         "seconds": round(time.perf_counter() - started, 1)},
        # One manifest for the whole addendum, beside the cohort directories rather than
        # inside any one of them.
        RUNS / "addendum_f_manifest.json",
    )


if __name__ == "__main__":
    main()
