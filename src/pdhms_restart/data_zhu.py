"""Zhu et al. (2025) smartphone finger-drawing indexing, loading and audit helpers.

Supplement S2 of <https://doi.org/10.1371/journal.pone.0327733>. One comma-separated
``.txt`` per participant and task, named ``NNN_<type>_<task>_R.txt``. The distributed
``data description.docx`` states the nine columns::

    Coordinate-x, Coordinate-y, timestamp, Velocity-x, Velocity-y,
    Acceleration-x, Acceleration-y, Jerk-x, Jerk-y

with the timestamp starting at zero in milliseconds, coordinates in screen pixels, and the
conversion to physical units ``x_dpi = 403.411``, ``y_dpi = 401.594``. Participants 1-28 are
Parkinson patients and 29-58 are controls.

Only the first three columns are read. The derived velocity, acceleration and jerk columns
are deliberately ignored: the method computes speed from position and time itself, and
mixing the authors' own derivatives in would change what the encoding means.

Consequences of what this cohort does *not* record:

* **No pressure and no pen angles.** The internal azimuth, altitude and pressure columns are
  zero, so only the static and speed encodings may be rendered here.
* **No contact flag.** These are touch samples: a sample exists only while the finger is on
  the glass, so every stored sample is treated as in contact. Breaks come only from the
  time-step rule in :mod:`pdhms_restart.sampling`.
* **Physical scale is available** through the screen DPI, so the fixed-physical-scale arm
  uses millimetres rather than device units; see :data:`PIXELS_PER_MM_X`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import re

import numpy as np
import pandas as pd

from .sampling import repair


POSITIVE_LABEL = "PD"
NEGATIVE_LABEL = "H"
LABEL_NAMES = {POSITIVE_LABEL: "Parkinson disease", NEGATIVE_LABEL: "control"}

COLUMNS = ("y", "x", "timestamp", "state", "azimuth", "altitude", "pressure")
SOURCE_COLUMNS = (
    "x", "y", "time_ms", "velocity_x", "velocity_y",
    "acceleration_x", "acceleration_y", "jerk_x", "jerk_y",
)

PIXELS_PER_MM_X = 403.411 / 25.4
PIXELS_PER_MM_Y = 401.594 / 25.4

TASK_SLOTS = {1: ("SPIR", "spiral"), 2: ("WAVE", "wavy")}
SOURCE_TO_SLOT = {source: slot for slot, (source, _) in TASK_SLOTS.items()}
TASK_NAMES = {slot: name for slot, (_, name) in TASK_SLOTS.items()}

FILE_PATTERN = re.compile(
    r"^(?P<number>\d{3})_(?P<group>PD|HC)_(?P<task>SPIR|WAVE)_(?P<hand>[A-Z])\.txt$"
)
GROUP_TO_LABEL = {"PD": POSITIVE_LABEL, "HC": NEGATIVE_LABEL}


@dataclass(frozen=True)
class Sample:
    """One Zhu et al. recording and its participant-level class label."""

    path: Path
    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    source_task: int = 0
    task_name: str = ""


@dataclass(frozen=True)
class AuditRow:
    """Structural checks for one recording."""

    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    relative_path: str
    declared_points: int
    observed_points: int
    count_matches: bool
    finite: bool
    state_values_valid: bool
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


def read_source(path: Path) -> np.ndarray:
    """All nine raw columns of one recording, blank lines dropped."""

    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    points = np.array([[float(value) for value in line.split(",")] for line in lines], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(f"{path}: expected nine columns, got {points.shape}.")
    return points


def read_labels(dataset_root: Path) -> dict[str, str]:
    """Map every participant identifier to ``PD`` or ``H`` from its file name."""

    labels: dict[str, str] = {}
    for path in sorted(dataset_root.rglob("*.txt")):
        match = FILE_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        subject_id = f"{match.group('group')}{match.group('number')}"
        label = GROUP_TO_LABEL[match.group("group")]
        if labels.setdefault(subject_id, label) != label:
            raise ValueError(f"Conflicting labels for participant {subject_id!r}.")
    return labels


def to_internal(source: np.ndarray) -> np.ndarray:
    """Reorder raw Zhu columns into the convention the renderers expect.

    Unlike the tablet cohorts, ``y`` is **not** negated: these are Android screen
    coordinates, whose origin is the top-left corner and whose vertical axis already
    increases downward, the same direction as an image row index.
    """

    rows = source.shape[0]
    zeros = np.zeros(rows, dtype=np.float64)
    return np.column_stack(
        (
            source[:, 1],
            source[:, 0],
            source[:, 2],
            np.ones(rows, dtype=np.float64),
            zeros,
            zeros,
            zeros,
        )
    )


def index_samples(dataset_root: Path, tasks: list[int] | None = None) -> list[Sample]:
    """Index every recording in the supplement."""

    samples: list[Sample] = []
    unparsed: list[Path] = []
    for path in sorted(dataset_root.rglob("*.txt")):
        match = FILE_PATTERN.fullmatch(path.name)
        if match is None:
            unparsed.append(path)
            continue
        slot = SOURCE_TO_SLOT[match.group("task")]
        if tasks is not None and slot not in tasks:
            continue
        samples.append(
            Sample(
                path=path,
                subject_id=f"{match.group('group')}{match.group('number')}",
                task_id=slot,
                repetition_id=1,
                label=GROUP_TO_LABEL[match.group("group")],
                source_task=slot,
                task_name=TASK_NAMES[slot],
            )
        )
    if unparsed:
        raise ValueError(f"Unrecognized file names: {[str(path) for path in unparsed]}")
    keys = [(sample.subject_id, sample.task_id) for sample in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("More than one recording for a participant/task slot.")
    return sorted(samples, key=lambda item: (item.task_id, item.subject_id))


def load_svc(path: Path) -> tuple[int, np.ndarray]:
    """Declared (= observed) point count and one repaired recording in internal order."""

    source = read_source(path)
    points, _ = repair(to_internal(source))
    return int(source.shape[0]), points


def audit_samples(samples: list[Sample], dataset_root: Path) -> pd.DataFrame:
    """Audit each recording and return one row per recording."""

    rows: list[dict[str, object]] = []
    for sample in samples:
        source = read_source(sample.path)
        points, counts = repair(to_internal(source))
        deltas = np.diff(points[:, 2])
        surface_points = points[:, 3] > 0
        surface_segments = surface_points[:-1] & surface_points[1:]
        surface_deltas = deltas[surface_segments]
        rows.append(
            asdict(
                AuditRow(
                    subject_id=sample.subject_id,
                    task_id=sample.task_id,
                    repetition_id=sample.repetition_id,
                    label=sample.label,
                    relative_path=sample.path.relative_to(dataset_root).as_posix(),
                    declared_points=int(source.shape[0]),
                    observed_points=int(points.shape[0]),
                    count_matches=True,
                    finite=bool(np.all(np.isfinite(source))),
                    state_values_valid=bool(np.all(np.isin(points[:, 3], (0.0, 1.0)))),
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
    return pd.DataFrame(rows).sort_values(["task_id", "subject_id"])
