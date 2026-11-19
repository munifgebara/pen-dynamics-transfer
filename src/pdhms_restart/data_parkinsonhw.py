"""ParkinsonHW (UCI 395) indexing, loading and audit helpers.

One ``.txt`` per participant holds two or three test blocks concatenated, separated by the
``Test ID`` column. The distributed dictionary (``readme.txt``, reproduced verbatim below)
is the only authority on the column meanings::

    X ; Y; Z; Pressure; GripAngle; Timestamp; Test ID

    Test ID:
    0: Static Spiral Test  (Draw on the given spiral pattern)
    1: Dynamic Spiral Test (Spiral pattern will blink in a certain time, ...)
    2: Circular Motion Test (Subjects draw circles around the red point)

What the dictionary does **not** give is a pen-contact flag, an azimuth or an altitude. The
decisions taken because of that are recorded in ``PROTOCOL-parkinsonhw.md`` and summarised
here:

* **Contact.** Every stored sample is treated as pen-down. This is not the pressure proxy
  suggested in earlier notes: in test blocks 0 and 1 pressure is strictly positive for every
  sample of every participant, so a pressure threshold would mark nothing. Breaks therefore
  come only from the time-step rule in :mod:`pdhms_restart.sampling`.
* **GripAngle** occupies the internal ``altitude`` slot because that slot is consumed as a
  plain per-segment scalar, which is exactly what a grip angle is here. This is a storage
  decision, **not** a claim that GripAngle is pen altitude. The encoding built from it is
  named ``G``, never ``A``.
* **Azimuth** has no counterpart in this cohort, so the internal azimuth column is zero and
  the azimuth encoding must not be rendered.
* **Z** is discarded: it is zero in roughly 95 % of samples and the dictionary does not say
  what it measures.
* **Test block 2** is excluded from the cohort. Its pressure is identically zero for whole
  blocks (23 of the 54 participants that have it), which is incompatible with a pen writing
  on a surface, and it is present for only 54 of 77 participants.
* The earlier UCI edition 358 is excluded: 35 of its 40 files are byte-identical to files of
  edition 395 and the remaining five are variants of controls C_0001, C_0002, C_0005, C_0006
  and C_0007, so it contributes no new participant and would double-count five.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from .sampling import repair


POSITIVE_LABEL = "PD"
NEGATIVE_LABEL = "H"
LABEL_NAMES = {POSITIVE_LABEL: "Parkinson disease", NEGATIVE_LABEL: "control"}

COLUMNS = ("y", "x", "timestamp", "state", "azimuth", "altitude", "pressure")
SOURCE_COLUMNS = ("x", "y", "z", "pressure", "grip_angle", "timestamp", "test_id")

TASK_SLOTS = {1: (0, "static-spiral"), 2: (1, "dynamic-spiral")}
SOURCE_TO_SLOT = {source: slot for slot, (source, _) in TASK_SLOTS.items()}
TASK_NAMES = {slot: name for slot, (_, name) in TASK_SLOTS.items()}
EXCLUDED_TEST_IDS = (2,)

SOURCE_DIRECTORIES = (
    (Path("hw_dataset") / "control", NEGATIVE_LABEL),
    (Path("hw_dataset") / "parkinson", POSITIVE_LABEL),
    (Path("new_dataset") / "parkinson", POSITIVE_LABEL),
)


@dataclass(frozen=True)
class Sample:
    """One ParkinsonHW test block and its participant-level class label."""

    path: Path
    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    source_task: int = 0
    task_name: str = ""


@dataclass(frozen=True)
class AuditRow:
    """Structural checks for one test block."""

    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    source_task: int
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


def subject_id_of(path: Path) -> str:
    """Participant identifier: the file stem, upper-cased, which is unique in this cohort."""

    return path.stem.upper()


def read_source(path: Path) -> np.ndarray:
    """All seven raw ParkinsonHW columns of one participant file."""

    points = np.loadtxt(path, delimiter=";", dtype=np.float64, ndmin=2)
    if points.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(f"{path}: expected seven columns, got {points.shape}.")
    return points


def read_labels(dataset_root: Path) -> dict[str, str]:
    """Map every participant identifier to ``PD`` or ``H`` from its source directory."""

    labels: dict[str, str] = {}
    for relative, label in SOURCE_DIRECTORIES:
        for path in sorted((dataset_root / relative).glob("*.txt")):
            subject_id = subject_id_of(path)
            if subject_id in labels:
                raise ValueError(f"Duplicate participant identifier {subject_id!r}.")
            labels[subject_id] = label
    return labels


def to_internal(source: np.ndarray) -> np.ndarray:
    """Reorder raw ParkinsonHW columns into the convention the renderers expect.

    The tablet's vertical axis increases upward, while an image row index increases
    downward, so ``y`` is negated here. The evidence is in ``runs/visual_check``: without
    the negation the rendered handwriting is mirrored top to bottom. The reflection is
    rigid and identical for every recording of the cohort, so it cannot change any
    contrast computed inside the cohort; it is applied so that the pictures are legible
    and so that an upright-trained ImageNet backbone sees upright strokes.
    """

    rows = source.shape[0]
    return np.column_stack(
        (
            -source[:, 1],
            source[:, 0],
            source[:, 5],
            np.ones(rows, dtype=np.float64),
            np.zeros(rows, dtype=np.float64),
            source[:, 4],
            source[:, 3],
        )
    )


def index_samples(dataset_root: Path, tasks: list[int] | None = None) -> list[Sample]:
    """Index every retained test block of every participant."""

    samples: list[Sample] = []
    for relative, label in SOURCE_DIRECTORIES:
        for path in sorted((dataset_root / relative).glob("*.txt")):
            source = read_source(path)
            for source_task in sorted(set(source[:, 6].astype(int).tolist())):
                if source_task in EXCLUDED_TEST_IDS:
                    continue
                if source_task not in SOURCE_TO_SLOT:
                    raise ValueError(f"{path}: unexpected Test ID {source_task}.")
                slot = SOURCE_TO_SLOT[source_task]
                if tasks is not None and slot not in tasks:
                    continue
                samples.append(
                    Sample(
                        path=path,
                        subject_id=subject_id_of(path),
                        task_id=slot,
                        repetition_id=1,
                        label=label,
                        source_task=source_task,
                        task_name=TASK_NAMES[slot],
                    )
                )
    keys = [(sample.subject_id, sample.task_id) for sample in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("More than one block for a participant/task slot.")
    return sorted(samples, key=lambda item: (item.task_id, item.subject_id))


def load_block(path: Path, source_task: int) -> tuple[int, np.ndarray]:
    """Declared (= observed) point count and one repaired block in internal order."""

    source = read_source(path)
    block = source[source[:, 6].astype(int) == source_task]
    if block.shape[0] == 0:
        raise ValueError(f"{path}: no samples with Test ID {source_task}.")
    declared = int(block.shape[0])
    points, _ = repair(to_internal(block))
    return declared, points


def load_svc(path: Path, source_task: int = 0) -> tuple[int, np.ndarray]:
    """Reader-contract alias of :func:`load_block`."""

    return load_block(path, source_task)


def audit_samples(samples: list[Sample], dataset_root: Path) -> pd.DataFrame:
    """Audit each test block and return one row per block."""

    rows: list[dict[str, object]] = []
    digests: dict[Path, str] = {}
    for sample in samples:
        source = read_source(sample.path)
        block = source[source[:, 6].astype(int) == sample.source_task]
        points, counts = repair(to_internal(block))
        deltas = np.diff(points[:, 2])
        surface_points = points[:, 3] > 0
        surface_segments = surface_points[:-1] & surface_points[1:]
        surface_deltas = deltas[surface_segments]
        if sample.path not in digests:
            digests[sample.path] = sha256_file(sample.path)
        rows.append(
            asdict(
                AuditRow(
                    subject_id=sample.subject_id,
                    task_id=sample.task_id,
                    repetition_id=sample.repetition_id,
                    label=sample.label,
                    source_task=sample.source_task,
                    relative_path=sample.path.relative_to(dataset_root).as_posix(),
                    declared_points=int(block.shape[0]),
                    observed_points=int(points.shape[0]),
                    count_matches=True,
                    finite=bool(np.all(np.isfinite(block))),
                    state_values_valid=bool(np.all(np.isin(points[:, 3], (0.0, 1.0)))),
                    duplicate_timestamps_removed=counts["duplicate_timestamps_removed"],
                    gap_breaks_inserted=counts["gap_breaks_inserted"],
                    negative_timestamp_steps=int(np.count_nonzero(surface_deltas < 0)),
                    zero_timestamp_steps=int(np.count_nonzero(surface_deltas == 0)),
                    surface_points=int(np.count_nonzero(surface_points)),
                    surface_segments=int(np.count_nonzero(surface_segments)),
                    sha256=digests[sample.path],
                )
            )
        )
    return pd.DataFrame(rows).sort_values(["task_id", "subject_id"])
