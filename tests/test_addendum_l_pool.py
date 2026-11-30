"""The leakage rule of addendum L, and the clean plane of L3.

Addendum L's validity rests on one claim: no participant of the held-out cohort enters its
pretraining pool. The runner asserts it, and an assertion nobody tested is an assertion that may
not fire, so it is tested here against a pool built to break it.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import l1_cross_corpus as l1  # noqa: E402


def stub(name: str, subjects: list[str], labels: list[int]) -> None:
    """Put a tiny fake cohort in the cache, so the pool can be built without reading any image."""

    images = np.zeros((len(subjects), 3, 4, 4), dtype=np.uint8)
    truth = np.asarray(labels, dtype=np.int8)
    frame = pd.DataFrame(
        {"cohort": name, "subject": [f"{name}:{value}" for value in subjects], "label": truth}
    )
    l1._CACHE[name] = (images, truth, frame)


@pytest.fixture(autouse=True)
def clean_cache():
    l1._CACHE.clear()
    yield
    l1._CACHE.clear()


def test_the_target_contributes_no_row_to_its_own_pool():
    for name in l1.SOURCES:
        stub(name, ["01", "02", "03", "04"], [0, 1, 0, 1])
    images, truth, frame = l1.pool_for("pahaw")
    assert "pahaw" not in set(frame.cohort)
    assert len(frame) == len(images) == len(truth) == 4 * (len(l1.SOURCES) - 1)


def test_subject_identifiers_that_collide_across_corpora_stay_distinct():
    # "01" exists in several corpora; without the namespace a pool would silently merge two
    # different people, which is the exact failure the assertion is there to catch.
    for name in l1.SOURCES:
        stub(name, ["01", "02"], [0, 1])
    _, _, frame = l1.pool_for("zhu")
    assert frame.subject.nunique() == len(frame)
    assert "zhu:01" not in set(frame.subject)


def test_a_pool_carrying_the_target_is_refused():
    for name in l1.SOURCES:
        stub(name, ["01", "02"], [0, 1])
    # Forge the failure the assertion exists for: a source frame mislabelled as the target.
    images, truth, frame = l1._CACHE["drotar"]
    l1._CACHE["drotar"] = (images, truth, frame.assign(cohort="pahaw"))
    with pytest.raises(AssertionError):
        l1.pool_for("pahaw")


def test_character_trajectories_and_svc2004_are_never_sources():
    # Their labels are character identity and genuine-versus-forgery. Addendum L declares the
    # exclusion; this is the exclusion, in code.
    assert "chartraj" not in l1.SOURCES
    assert "svc2004" not in l1.SOURCES
    assert "chartraj" in l1.TARGETS


def test_the_held_in_slice_is_stratified_by_cohort():
    # A pool of five corpora of very different sizes would otherwise hold out mostly DiaGraMo.
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "cohort": name,
                    "subject": [f"{name}:{index:03d}" for index in range(size)],
                    "label": [index % 2 for index in range(size)],
                }
            )
            for name, size in (("diagramo", 200), ("zhu", 20), ("drotar", 20))
        ],
        ignore_index=True,
    )
    held = l1.held_in(frame, 1)
    assert 0.15 * len(frame) <= len(held) <= 0.25 * len(frame)
    for name in ("diagramo", "zhu", "drotar"):
        assert any(subject.startswith(f"{name}:") for subject in held)


def test_every_target_has_its_own_pretraining_seed():
    assert len(set(l1.PRETRAIN_SEED.values())) == len(l1.TARGETS)


def test_the_clean_plane_is_the_signal_itself_masked_to_the_ink():
    import k1_finetune as k1
    from common import COHORTS

    cohort = COHORTS["zhu"]
    try:
        metadata, _ = k1.cohort_frame(cohort)
    except Exception as failure:  # pragma: no cover - the cohort is not extracted here
        pytest.skip(f"zhu metadata unavailable: {failure}")
    one = metadata.iloc[:1]
    if not (l1.RUNS / one["image_V0_static"].iloc[0]).exists():
        pytest.skip("zhu renders are not on disk")

    k2 = k1.planes(cohort, one, "k2_stack")[0]
    clean = l1.clean_planes(cohort, one, "l3_clean_stack")[0]
    assert k2.shape == clean.shape
    ink = clean[0]
    assert np.array_equal(ink, k2[0])  # plane 0 is the same density in both arms

    support = ink > 0
    for plane in range(1, clean.shape[0]):
        # Blank paper carries no signal, rather than the renderer's red 255.
        assert clean[plane][~support].max(initial=0) == 0
        # On the support the plane is the signal itself, so it is never below K2's ink*signal.
        assert (clean[plane][support].astype(int) >= k2[plane][support].astype(int)).all()
        # And it is strictly above somewhere, or the two arms would be the same arm.
        assert (clean[plane][support].astype(int) > k2[plane][support].astype(int)).any()
