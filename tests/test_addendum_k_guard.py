"""The guard that keeps addendum K off the confirmation splits, and the K2 plane assembly.

Addendum K's whole protection is that no script of the exploratory layer may read the confirmation
partition. A guard nobody tested is a guard that may not work, so it is tested here against the
exact value it has to refuse.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import CONFIRMATION, VALIDATION  # noqa: E402
import k1_finetune  # noqa: E402


def test_guard_refuses_the_confirmation_master_seed():
    with pytest.raises(SystemExit) as stop:
        k1_finetune.guard({"master_seed": CONFIRMATION["master_seed"]})
    assert "CONFIRMATION" in str(stop.value)


def test_guard_refuses_a_seed_it_does_not_recognise():
    with pytest.raises(SystemExit):
        k1_finetune.guard({"master_seed": 1})


def test_guard_accepts_the_screening_master_seed():
    splits = {"master_seed": VALIDATION["master_seed"], "outer_splits": []}
    assert k1_finetune.guard(splits) is splits


def test_the_two_master_seeds_are_still_different():
    # If these ever coincide the guard above is vacuous and the layer has no protection at all.
    assert VALIDATION["master_seed"] != CONFIRMATION["master_seed"]


def test_background_fill_matches_the_representation():
    # White paper for an RGB render, no ink for a stack. Anything else puts a frame in the
    # training images and nowhere else.
    assert k1_finetune.background(3) == 1.0
    assert k1_finetune.background(5) == 0.0


def test_standardise_maps_white_paper_consistently():
    white = np.ones((1, 3, 4, 4), dtype=np.float32)
    import torch

    values = k1_finetune.standardise(torch.from_numpy(white), 3)
    expected = (1.0 - 0.485) / 0.229
    assert values[0, 0].min() == pytest.approx(expected, abs=1e-5)

    ink = np.zeros((1, 5, 4, 4), dtype=np.float32)
    stacked = k1_finetune.standardise(torch.from_numpy(ink), 5)
    assert stacked.max() == pytest.approx(-1.0)


def test_stack_first_convolution_preserves_activation_scale():
    import torch

    three = k1_finetune.network(3)
    five = k1_finetune.network(5)
    assert five.conv1.weight.shape == (64, 5, 7, 7)
    # The pretrained kernel averaged over its inputs and replicated, scaled by 3/channels, so a
    # uniform input gives the same pre-activation sum as the three-channel model does.
    uniform_three = torch.ones(1, 3, 224, 224)
    uniform_five = torch.ones(1, 5, 224, 224)
    with torch.inference_mode():
        a = float(three.conv1(uniform_three).sum())
        b = float(five.conv1(uniform_five).sum())
    assert b == pytest.approx(a, rel=1e-3)
