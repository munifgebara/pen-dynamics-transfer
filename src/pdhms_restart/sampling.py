"""Timestamp repairs applied before a recording reaches the renderers.

The renderers of the VISAPP paper assume what PaHaW provides: a strictly increasing
millisecond clock and an explicit pen-contact flag. Cohorts beyond PaHaW break one or both
assumptions, so every reader in this project funnels its recordings through the two
label-free repairs declared here. Both are counted per recording by the readers' audits.

``collapse_duplicate_timestamps``
    Consecutive samples sharing a timestamp are reduced to the last of the run. Written for
    DiaGraMo, where pen-down onsets repeat a position with an updated pressure; a zero time
    step would otherwise divide by zero inside the speed signal.

``insert_gap_breaks``
    A time step that is non-positive, or far larger than the recording's own sampling
    period, does not describe one continuous movement between two samples: it is a clock
    fault or a pause during which samples were not stored. A synthetic pen-up sample is
    inserted inside such a step, which removes exactly that one segment from every image and
    from the derivative runs of the kinematic extractor, and leaves its neighbours intact.
    The threshold is a multiple of the recording's **median** step, so it adapts to the
    device rate without any cohort statistic or class information.
"""

from __future__ import annotations

import numpy as np


GAP_MEDIAN_MULTIPLE = 10.0
"""A step above this multiple of the recording's median step breaks the stroke."""


def collapse_duplicate_timestamps(points: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep the last sample of each run of equal timestamps (internal column 2)."""

    if points.ndim != 2 or points.shape[1] != 7:
        raise ValueError(f"Expected shape (n, 7), got {points.shape}.")
    if points.shape[0] < 2:
        return points, 0
    keep = np.ones(points.shape[0], dtype=bool)
    keep[:-1] = np.diff(points[:, 2]) != 0
    return points[keep], int(np.count_nonzero(~keep))


def gap_threshold_ms(points: np.ndarray) -> float:
    """Step size above which a segment is treated as a break, or ``inf`` if undefined."""

    if points.shape[0] < 3:
        return float("inf")
    steps = np.diff(points[:, 2])
    positive = steps[steps > 0]
    if positive.size == 0:
        return float("inf")
    return float(np.median(positive) * GAP_MEDIAN_MULTIPLE)


def insert_gap_breaks(points: np.ndarray) -> tuple[np.ndarray, int]:
    """Insert a pen-up sample inside every non-positive or over-long time step.

    The inserted sample copies its predecessor, including the timestamp, and carries
    ``state = 0``. Because a segment is drawn only when both of its endpoints are in
    contact, the one offending segment disappears while both neighbouring segments survive.
    Inserted samples are never in contact, so they enter neither the contact bounding box
    nor the within-recording signal percentiles.
    """

    if points.ndim != 2 or points.shape[1] != 7:
        raise ValueError(f"Expected shape (n, 7), got {points.shape}.")
    if points.shape[0] < 2:
        return points, 0
    steps = np.diff(points[:, 2])
    offending = np.flatnonzero((steps <= 0) | (steps > gap_threshold_ms(points)))
    if offending.size == 0:
        return points, 0
    breaks = points[offending].copy()
    breaks[:, 3] = 0.0
    repaired = np.insert(points, offending + 1, breaks, axis=0)
    return repaired, int(offending.size)


def repair(points: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Apply both repairs in order and report how often each one fired."""

    collapsed, duplicates = collapse_duplicate_timestamps(points)
    repaired, breaks = insert_gap_breaks(collapsed)
    return repaired, {"duplicate_timestamps_removed": duplicates, "gap_breaks_inserted": breaks}
