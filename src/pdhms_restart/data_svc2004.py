"""SVC2004 Task 2 indexing, loading and audit helpers (pipeline verification only).

<https://cse.hkust.edu.hk/svc2004/download.html>. Forty writers contribute forty signatures
each: ``U<writer>S<index>.TXT``, where indices 1-20 are genuine signatures of that writer and
21-40 are skilled forgeries of it. The published specification gives a declared point count
on the first line and then seven fields per point::

    X-coordinate  Y-coordinate  time stamp  button status  azimuth  altitude  pressure

which is the same channel set as PaHaW. That is the whole point of including this dataset:
it is the regression target for the reader and the nine renderers, not a clinical cohort.
Its labels are genuine versus forged, so nothing here speaks to Parkinson's disease or to
dysgraphia, and the participant-level protocol of the paper does not apply - each writer
contributes recordings of *both* classes.

The only reading decision: ``button status`` takes the documented values 0 and 1 for 99.7 %
of samples but also 2, 3, 4 and 5 for 1,093 samples out of 333,133. Contact is therefore
defined as ``status == 1`` exactly, and the audit counts the undocumented values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import re

import numpy as np
import pandas as pd

from .sampling import repair


POSITIVE_LABEL = "FORGED"
NEGATIVE_LABEL = "GENUINE"
LABEL_NAMES = {POSITIVE_LABEL: "skilled forgery", NEGATIVE_LABEL: "genuine signature"}

COLUMNS = ("y", "x", "timestamp", "state", "azimuth", "altitude", "pressure")
SOURCE_COLUMNS = ("x", "y", "timestamp", "button_status", "azimuth", "altitude", "pressure")

FILE_PATTERN = re.compile(r"^U(?P<writer>\d+)S(?P<index>\d+)\.TXT$", re.IGNORECASE)
GENUINE_INDICES = range(1, 21)
CONTACT_STATUS = 1
DOCUMENTED_STATUS = (0, 1)


@dataclass(frozen=True)
class Sample:
    """One SVC2004 signature, its writer and its genuine/forged label."""

    path: Path
    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    writer_id: str = ""
    task_name: str = "signature"


@dataclass(frozen=True)
class AuditRow:
    """Structural checks for one signature."""

    subject_id: str
    writer_id: str
    task_id: int
    repetition_id: int
    label: str
    relative_path: str
    declared_points: int
    observed_points: int
    count_matches: bool
    finite: bool
    state_values_valid: bool
    undocumented_status_samples: int
    duplicate_timestamps_removed: int
    gap_breaks_inserted: int
    negative_timestamp_steps: int
    zero_timestamp_steps: int
    surface_points: int
    surface_segments: int
    sha256: str


def sha256_file(path: Path) -> str:
    """Return a lowercase SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(path: Path) -> tuple[int, np.ndarray]:
    """Declared count and the seven raw SVC2004 columns."""

    with path.open("r", encoding="utf-8") as stream:
        declared = int(stream.readline().strip())
    points = np.loadtxt(path, dtype=np.float64, skiprows=1, ndmin=2)
    if points.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(f"{path}: expected seven columns, got {points.shape}.")
    return declared, points


def to_internal(source: np.ndarray) -> np.ndarray:
    """Reorder raw SVC2004 columns into the convention the renderers expect.

    The tablet's vertical axis increases upward, while an image row index increases
    downward, so ``y`` is negated here. The evidence is in ``runs/visual_check``: without
    the negation the rendered handwriting is mirrored top to bottom. The reflection is
    rigid and identical for every recording of the cohort, so it cannot change any
    contrast computed inside the cohort; it is applied so that the pictures are legible
    and so that an upright-trained ImageNet backbone sees upright strokes.
    """

    return np.column_stack(
        (
            -source[:, 1],
            source[:, 0],
            source[:, 2],
            (source[:, 3] == CONTACT_STATUS).astype(np.float64),
            source[:, 4],
            source[:, 5],
            source[:, 6],
        )
    )


def read_labels(dataset_root: Path) -> dict[str, str]:
    """Map every signature identifier to ``GENUINE`` or ``FORGED``."""

    labels: dict[str, str] = {}
    for sample in index_samples(dataset_root):
        labels[sample.subject_id] = sample.label
    return labels


def index_samples(dataset_root: Path, tasks: list[int] | None = None) -> list[Sample]:
    """Index every signature of Task 2."""

    samples: list[Sample] = []
    unparsed: list[Path] = []
    for path in sorted((dataset_root / "Task2").glob("*")):
        if not path.is_file():
            continue
        match = FILE_PATTERN.fullmatch(path.name)
        if match is None:
            unparsed.append(path)
            continue
        writer = int(match.group("writer"))
        index = int(match.group("index"))
        if tasks is not None and 1 not in tasks:
            continue
        samples.append(
            Sample(
                path=path,
                subject_id=f"U{writer:02d}S{index:02d}",
                task_id=1,
                repetition_id=index,
                label=NEGATIVE_LABEL if index in GENUINE_INDICES else POSITIVE_LABEL,
                writer_id=f"U{writer:02d}",
            )
        )
    if unparsed:
        raise ValueError(f"Unrecognized file names: {[str(path) for path in unparsed]}")
    return sorted(samples, key=lambda item: (item.writer_id, item.repetition_id))


def load_svc(path: Path) -> tuple[int, np.ndarray]:
    """Declared point count and one repaired signature in internal order."""

    declared, source = read_source(path)
    points, _ = repair(to_internal(source))
    return declared, points


def audit_samples(samples: list[Sample], dataset_root: Path) -> pd.DataFrame:
    """Audit each signature and return one row per file."""

    rows: list[dict[str, object]] = []
    for sample in samples:
        declared, source = read_source(sample.path)
        points, counts = repair(to_internal(source))
        deltas = np.diff(points[:, 2])
        surface_points = points[:, 3] > 0
        surface_segments = surface_points[:-1] & surface_points[1:]
        surface_deltas = deltas[surface_segments]
        rows.append(
            asdict(
                AuditRow(
                    subject_id=sample.subject_id,
                    writer_id=sample.writer_id,
                    task_id=sample.task_id,
                    repetition_id=sample.repetition_id,
                    label=sample.label,
                    relative_path=sample.path.relative_to(dataset_root).as_posix(),
                    declared_points=declared,
                    observed_points=int(source.shape[0]),
                    count_matches=declared == int(source.shape[0]),
                    finite=bool(np.all(np.isfinite(source))),
                    state_values_valid=bool(np.all(np.isin(points[:, 3], (0.0, 1.0)))),
                    undocumented_status_samples=int(
                        np.count_nonzero(~np.isin(source[:, 3], DOCUMENTED_STATUS))
                    ),
                    duplicate_timestamps_removed=counts["duplicate_timestamps_removed"],
                    gap_breaks_inserted=counts["gap_breaks_inserted"],
                    negative_timestamp_steps=int(np.count_nonzero(surface_deltas < 0)),
                    zero_timestamp_steps=int(np.count_nonzero(surface_deltas == 0)),
                    surface_points=int(np.count_nonzero(surface_points)),
                    surface_segments=int(np.count_nonzero(surface_segments)),
                    sha256=sha256_file(sample.path),
                )
            )
        )
    return pd.DataFrame(rows).sort_values(["writer_id", "repetition_id"])
