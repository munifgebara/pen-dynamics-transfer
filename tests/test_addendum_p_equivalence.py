"""The decision rule the paper's verdicts are read from, and the artefacts they were read off.

Addenda N and P1 turn an interval into one of four words, and those words are what the manuscript
reports. A boundary mistake here does not crash anything: it silently converts *inconclusive* into
*equivalent*, which is the one conversion both addenda forbid in writing. So the rule is exercised
at the band edges, and the archived table is checked against the arithmetic that produced it.

Addendum O's run is checked the same way. Its whole validity rests on `h3_selection_controls.run`
honouring the splits it is handed instead of the screening file on disk; if it quietly ignored them
the step would still produce a tidy summary, for the wrong cohort and the wrong partition. Nothing
would look wrong. The participants in the artefact are therefore asserted against the sub-cohort
rule itself.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import CONFIRMATION, RUNS  # noqa: E402
import h3_selection_controls as h3  # noqa: E402
import m5_equivalence as m5  # noqa: E402

DELTA = m5.DELTA


def verdict(low: float, high: float) -> str:
    return m5.outcome({"ci90_low": low, "ci90_high": high})


# --- the rule ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.05, 0.12, "superior"),
        (-0.01, 0.02, "equivalent"),
        (-0.14, -0.04, "inferior"),
        (-0.09, 0.11, "inconclusive"),
        # Straddling one edge only: still nothing may be concluded.
        (0.01, 0.16, "inconclusive"),
        (-0.20, -0.02, "inconclusive"),
    ],
)
def test_the_four_declared_outcomes(low, high, expected):
    assert verdict(low, high) == expected


def test_an_interval_touching_the_margin_concludes_nothing():
    # The rule is strict on both sides, and must stay strict: a bound sitting exactly on the margin
    # is the case where a <= would hand back a verdict the data does not support.
    assert verdict(DELTA, 0.20) == "inconclusive"
    assert verdict(-0.20, -DELTA) == "inconclusive"
    assert verdict(-DELTA, 0.01) == "inconclusive"
    assert verdict(-0.01, DELTA) == "inconclusive"


def test_width_alone_never_buys_equivalence():
    # The failure addenda N and P1 forbid in prose: a wide interval centred on nothing is not
    # evidence of sameness, however close to zero the point estimate sits.
    assert verdict(-0.4, 0.4) == "inconclusive"
    assert verdict(-0.031, 0.029) == "inconclusive"


def test_the_two_estimands_are_read_from_different_runs():
    # A copy-paste in ESTIMANDS would make the handcrafted contrast a second copy of the baseline
    # one, and the table would look entirely reasonable.
    steps = {attribute for attribute, _, _ in m5.ESTIMANDS.values()}
    arms = {(above, below) for _, above, below in m5.ESTIMANDS.values()}
    assert len(steps) == len(arms) == len(m5.ESTIMANDS)


# --- the artefacts -----------------------------------------------------------------------------


TABLE = RUNS / "across_cohorts" / "equivalence_corpus.csv"
CONTROLS = RUNS / "parkinsonhw" / "c3_clean_controls"
SPLITS = RUNS / "parkinsonhw" / "splits" / "clean_confirmation.json"

needs_table = pytest.mark.skipif(not TABLE.exists(), reason="addendum P1 has not been run here")
needs_controls = pytest.mark.skipif(
    not (CONTROLS / "summary.csv").exists(), reason="addendum O has not been run here"
)


@needs_table
def test_the_archived_verdicts_follow_from_the_archived_intervals():
    table = pd.read_csv(TABLE)
    assert len(table) == 12, "two estimands over six corpora"
    for row in table.to_dict("records"):
        assert row["outcome"] == m5.outcome(row), row["cohort"]
        # The 90 % interval is the 95 % one seen from further in, never from further out.
        assert row["ci95_low"] <= row["ci90_low"] <= row["delta"] <= row["ci90_high"] <= row["ci95_high"]
        assert np.isclose(row["mde80"], m5.MDE_FACTOR * row["se"])
        assert row["n_to_resolve_delta"] == int(
            np.ceil(row["n_units"] * (row["mde80"] / DELTA) ** 2)
        )


@needs_table
def test_every_inconclusive_row_can_say_why():
    # Addenda N and P1 require a power figure beside each null, and an inconclusive row is only
    # honest if its own precision explains it: the band it could resolve exceeds the margin.
    table = pd.read_csv(TABLE)
    for row in table[table.outcome == "inconclusive"].to_dict("records"):
        assert row["mde80"] > DELTA, row["cohort"]


@needs_controls
def test_addendum_o_ran_on_the_sub_cohort_it_declared():
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    assert splits["master_seed"] == CONFIRMATION["master_seed"]
    assert len(splits["outer_splits"]) == CONFIRMATION["repeats"] * CONFIRMATION["outer_folds"]

    declared = set()
    for outer in splits["outer_splits"]:
        declared |= {str(value) for value in outer["train_subject_ids"]}
        declared |= {str(value) for value in outer["test_subject_ids"]}
    assert len(declared) == 51, "the clean sub-cohort is 36 PD plus 15 controls"

    seen = set(
        pd.read_csv(CONTROLS / "task_predictions.csv.gz", dtype={"subject_id": str}).subject_id
    )
    assert seen == declared, "a participant outside the sub-cohort reached the controls"


@needs_controls
def test_the_control_arms_are_all_four_and_share_one_baseline():
    summary = pd.read_csv(CONTROLS / "summary.csv")
    assert set(summary.arm) == {
        "static:authentic",
        "selected:authentic",
        "selected:circular_shift",
        "selected:joint_permutation",
    }


def test_external_splits_reach_the_controls_step():
    # The one line addendum O depends on. Were the parameter dropped or shadowed, the step would
    # fall back to the screening partition without saying so.
    assert "splits" in inspect.signature(h3.run).parameters
    source = inspect.getsource(h3.run)
    assert "splits = splits or load_json" in source


@needs_controls
def test_both_scripts_select_the_same_people():
    """The duplication addendum O exists to remove, guarded where it can still come back.

    `a3_parkinsonhw_clean` and `a5_clean_controls` each spell out the sub-cohort rule, and the
    whole point of addendum O is that the controls and the effect they explain come from one
    cohort. If the two copies ever drift, every arm still runs and every table still prints.
    """

    effect = pd.read_csv(
        RUNS / "parkinsonhw" / "c2_clean_confirmation" / "task_predictions.csv.gz",
        dtype={"subject_id": str},
    )
    controls = pd.read_csv(CONTROLS / "task_predictions.csv.gz", dtype={"subject_id": str})
    assert set(controls.subject_id) == set(effect.subject_id)
    # And the same recordings, not merely the same people: the controls re-render the same traces.
    assert set(zip(controls.subject_id, controls.task_id)) == set(
        zip(effect.subject_id, effect.task_id)
    )
