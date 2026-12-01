"""The two rules addendum M's validity rests on, tested against the values they must refuse.

M2 pairs a run of its own against addendum G's run of another arm under the same partition. That is
sound only if the partition really is the same one and the two runs really are comparable. Both are
asserted in ``s1_seed_decomposition``, and an assertion nobody tested is an assertion that may not
fire, so each is exercised here against a case built to break it.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import CONFIRMATION, COHORTS, VALIDATION  # noqa: E402
import s1_seed_decomposition as s1  # noqa: E402


def test_a_seed_outside_the_declared_list_is_refused():
    # Addendum M declares addendum G's twenty seeds and no others, because a seed outside them has
    # no partition on disk to pair against.
    with pytest.raises(SystemExit):
        s1.declared_splits(COHORTS["zhu"], 20271231)


def test_the_confirmation_master_seed_is_refused_by_name():
    with pytest.raises(SystemExit) as stop:
        s1.declared_splits(COHORTS["zhu"], CONFIRMATION["master_seed"])
    assert "registered-layer" in str(stop.value)


def test_the_screening_master_seed_is_refused_too():
    # Not because it is protected, but because pairing against addendum G's resnet18_selected is
    # only valid under the identical partition, and the screening one is a different partition.
    with pytest.raises(SystemExit) as stop:
        s1.declared_splits(COHORTS["zhu"], VALIDATION["master_seed"])
    assert "registered-layer" in str(stop.value)


def test_the_declared_seeds_are_addendum_g_s_twenty():
    assert s1.SEEDS == tuple(range(20270101, 20270121))
    assert len(s1.SEEDS) == 20


def test_a_disagreeing_baseline_voids_the_pairing():
    # The failure this check exists for: the same arm, the same partition, two different numbers.
    # It means the runs are not comparable, so every M2 margin built across them is meaningless.
    with pytest.raises(AssertionError) as stop:
        s1.consistency("zhu", 20270101, {"lpq_static": 0.6272}, {"lpq_static": 0.6401})
    assert "not comparable" in str(stop.value)


def test_an_agreeing_baseline_passes_and_reports_its_gap():
    gap = s1.consistency("zhu", 20270101, {"lpq_static": 0.6272}, {"lpq_static": 0.6272})
    assert gap == pytest.approx(0.0, abs=1e-12)


def test_m2_never_writes_into_addendum_g_s_directories():
    assert s1.STEP != s1.G_STEP
    assert s1.CLEAN_STEP != s1.G_CLEAN_STEP
    assert "resnet18_static" in s1.ARMS
    # resnet18_selected is addendum G's, read and never re-run, or the pairing would cost a
    # selection sweep for a number that already exists.
    assert "resnet18_selected" not in s1.ARMS


def test_nothing_is_reported_below_the_five_seed_minimum():
    frame = pd.DataFrame(
        {
            "cohort": ["zhu"] * 4,
            "seed": list(s1.SEEDS[:4]),
            "within_lpq": [0.11, 0.10, 0.12, 0.09],
            "within_resnet18": [0.01, 0.02, 0.00, 0.01],
            "lpq_static_gap": [0.0] * 4,
        }
    )
    table = s1.summarise(frame)
    assert int(table.lpq_seeds.iloc[0]) == 4
    assert np.isnan(table.lpq_mean.iloc[0])
    assert np.isnan(table.resnet18_mean.iloc[0])


def test_five_seeds_is_enough_to_report():
    frame = pd.DataFrame(
        {
            "cohort": ["zhu"] * 5,
            "seed": list(s1.SEEDS[:5]),
            "within_lpq": [0.11, 0.10, 0.12, 0.09, 0.10],
            "within_resnet18": [0.01, 0.02, 0.00, 0.01, 0.01],
            "lpq_static_gap": [0.0] * 5,
        }
    )
    table = s1.summarise(frame)
    assert table.lpq_mean.iloc[0] == pytest.approx(0.104)
    assert table.resnet18_mean.iloc[0] == pytest.approx(0.01)
    # The confirmation draw travels beside the seed interval, so the table shows both.
    assert table.lpq_confirmation.iloc[0] == pytest.approx(0.109)
