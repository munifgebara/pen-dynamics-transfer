"""Addendum P1 — the four declared outcomes, read at corpus level, for both estimands.

Addendum I assigned equivalence outcomes per **task slot**, over a family the narrowed manuscript
no longer carries, and a verdict computed on a slot does not transfer to a corpus. Addendum N
declared the procedure for the handcrafted contrast and P1 for the within-descriptor one. This step
applies it, once, to both.

**Nothing is fitted here.** Every number is a re-slice of the archived `task_predictions.csv.gz` of
the confirmation runs, with the same resampler, the same bootstrap seed and the same randomisation
seed the stored 95 % intervals used. The only thing that is new is the percentile pair: the 90 %
interval the equivalence rule reads, beside the 95 % one the paper already prints.

    .venv/Scripts/python scripts/m5_equivalence.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import BOOTSTRAP, RANDOMIZATION_SEED, RUNS, save_json  # noqa: E402
from stats import (  # noqa: E402
    endpoint, holm, indicator_tensor, majority_fusion, paired_test, prepare, stratified_weights,
)

#: The margin, fixed in addendum I from the split-to-split noise and never per corpus.
DELTA = 0.03
#: 80 % power at a two-sided 5 %: z(0.975) + z(0.80).
MDE_FACTOR = float(sps.norm.ppf(0.975) + sps.norm.ppf(0.80))
#: The 90 % interval the four outcomes are read from.
TOST_LOW, TOST_HIGH = 5.0, 95.0


@dataclass(frozen=True)
class Row:
    key: str
    title: str
    #: Addendum F, where the within-descriptor margin the paper reports lives.
    within: Path
    #: The confirmation run, where the handcrafted arm sits beside the same minimap.
    competitive: Path


ROWS = (
    Row("parkinsonhw_clean", "ParkinsonHW, clean sub-cohort",
        RUNS / "parkinsonhw" / "f1_within_descriptor_clean",
        RUNS / "parkinsonhw" / "c2_clean_confirmation"),
    Row("zhu", "Zhu et al.",
        RUNS / "zhu" / "f1_within_descriptor", RUNS / "zhu" / "e4_confirmation"),
    Row("diagramo", "DiaGraMo",
        RUNS / "diagramo" / "f1_within_descriptor", RUNS / "diagramo" / "e4_confirmation"),
    Row("drotar", "Drotar-Dobes",
        RUNS / "drotar" / "f1_within_descriptor", RUNS / "drotar" / "e4_confirmation"),
    Row("pahaw", "PaHaW",
        RUNS / "pahaw" / "f1_within_descriptor", RUNS / "pahaw" / "e4_confirmation"),
    Row("chartraj", "Character Trajectories",
        RUNS / "chartraj" / "f1_within_descriptor", RUNS / "chartraj" / "e4_confirmation"),
)

#: name -> (step attribute, arm above, arm below). Estimand 1 is the paper's baseline contrast,
#: estimand 2 the handcrafted one; each is read from the run the paper reports it from.
ESTIMANDS = {
    "delta_dyn": ("within", "lpq_selected", "lpq_static"),
    "delta_hand": ("competitive", "lpq_selected", "kinematic83"),
}

INPUTS: list[str] = []


def contrast(step: Path, above: str, below: str) -> dict:
    """One corpus, one estimand: the stored predictions, re-read at two percentile pairs."""

    path = step / "task_predictions.csv.gz"
    INPUTS.append(str(path.relative_to(RUNS.parent)))
    frame = majority_fusion(pd.read_csv(path, dtype={"subject_id": str}), ["arm"])
    missing = {above, below} - set(frame.arm.unique())
    if missing:
        raise SystemExit(f"{step}: missing arm(s) {sorted(missing)}")
    participants, labels, cells = prepare(frame)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])
    left, right = frame[frame.arm == above], frame[frame.arm == below]
    result = paired_test(left, right, participants, cells,
                         BOOTSTRAP["resamples"], RANDOMIZATION_SEED, weights)
    ta, tb = (indicator_tensor(f, participants, cells) for f in (left, right))
    replicates = endpoint(ta, weights) - endpoint(tb, weights)
    se = float(np.std(replicates, ddof=1))
    return {
        "n_units": len(participants),
        "score_above": float(endpoint(ta)),
        "score_below": float(endpoint(tb)),
        "delta": result["delta"],
        "se": se,
        "ci95_low": result["ci_low"],
        "ci95_high": result["ci_high"],
        "ci90_low": float(np.percentile(replicates, TOST_LOW)),
        "ci90_high": float(np.percentile(replicates, TOST_HIGH)),
        "p_value": result["p_value"],
        "mde80": MDE_FACTOR * se,
    }


def outcome(row: dict) -> str:
    """The four declared outcomes, read off the 90 % interval and the fixed margin."""

    low, high = row["ci90_low"], row["ci90_high"]
    if low > DELTA:
        return "superior"
    if high < -DELTA:
        return "inferior"
    if low > -DELTA and high < DELTA:
        return "equivalent"
    return "inconclusive"


def main() -> None:
    records = []
    for name, (attribute, above, below) in ESTIMANDS.items():
        for row in ROWS:
            values = contrast(getattr(row, attribute), above, below)
            values["outcome"] = outcome(values)
            # What this corpus would need to resolve the margin, at its own measured precision.
            # An extrapolation from one SE, not a simulation: addendum N says so, and so does the
            # column name.
            values["n_to_resolve_delta"] = int(
                np.ceil(values["n_units"] * (values["mde80"] / DELTA) ** 2)
            )
            records.append({"estimand": name, "cohort": row.key, "title": row.title,
                            "above": above, "below": below, **values})
    table = pd.DataFrame(records)
    # Holm inside each estimand, the family being the six corpora. The equivalence outcomes are
    # read from intervals and stay uncorrected, which addendum I declared and N and P1 repeat.
    table["p_holm"] = pd.concat(
        [pd.Series(holm(group.p_value.tolist()), index=group.index)
         for _, group in table.groupby("estimand")]
    )
    out = RUNS / "across_cohorts"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "equivalence_corpus.csv", index=False)
    save_json(
        {"delta": DELTA, "mde_factor": MDE_FACTOR, "percentiles": [TOST_LOW, TOST_HIGH],
         "bootstrap": BOOTSTRAP, "randomization_seed": RANDOMIZATION_SEED,
         "addenda": ["I", "N", "P1"], "inputs": INPUTS,
         "counts": {name: group.outcome.value_counts().to_dict()
                    for name, group in table.groupby("estimand")}},
        out / "equivalence_corpus.json",
    )
    for name, group in table.groupby("estimand", sort=False):
        print(f"\n=== {name}")
        print(group[["cohort", "n_units", "delta", "ci90_low", "ci90_high", "ci95_low",
                     "ci95_high", "p_value", "p_holm", "mde80", "n_to_resolve_delta",
                     "outcome"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
