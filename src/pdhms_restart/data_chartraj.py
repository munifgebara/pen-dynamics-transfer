"""UCI Character Trajectories indexing, loading and audit helpers.

Data of Williams, B. H., *Character Trajectories*, UCI Machine Learning Repository
(DOI 10.24432/C58G7V): 2,858 pen-tip trajectories of 20 characters, all from **one writer**,
captured on a Wacom tablet at 200 Hz, with pen-tip force kept as a third channel.

This is the study's non-clinical counterpart, and it is here for one reason: it is a cohort in
which **the label is the shape**. A reader identifies a character from ink alone, so the static
trace should already be close to sufficient and a minimap should add little. That is the opposite
prediction to the Parkinson drawing cohorts, where the task fixes the shape and only the dynamics
separate the classes, and it is declared with a direction in ``PROTOCOL-chartraj.md`` before any
model was fitted here.

Structural differences from every other cohort, all of them consequences of the source:

* **No participant axis.** One writer produced everything, so a recording is its own unit and
  participant fusion is the identity. Splits are stratified over recordings, which is what the
  shared participant-stratified splitter reduces to when each unit is its own participant.
* **Binary task slots.** The machinery of this study classifies two classes. Three character
  pairs are declared, chosen for shape similarity before any metric, and each pair is one task
  slot: ``u``/``v``, ``o``/``a``, ``m``/``n``. The positive class is the second character.
* **Three encodings only.** The source has position and force; there is no azimuth and no
  altitude, so static, S and P are the whole set.
* **Reconstructed trace.** The released rows are smoothed, differentiated and normalised
  velocity, so position is recovered by integration in ``scripts/x1_chartraj_extract.py``, which
  writes the per-recording files this module reads. The speed channel is thus the quantity the
  archive actually stores and the trace is its integral — the inverse of every other cohort.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import re

import numpy as np
import pandas as pd

from .sampling import repair


POSITIVE_LABEL = "B"
NEGATIVE_LABEL = "A"
LABEL_NAMES = {NEGATIVE_LABEL: "first character of the pair", POSITIVE_LABEL: "second character"}

COLUMNS = ("y", "x", "timestamp", "state", "azimuth", "altitude", "pressure")
SOURCE_COLUMNS = ("x", "y", "time_ms", "state", "pressure")

SAMPLE_PATTERN = re.compile(r"^(?P<character>[a-z])_(?P<index>\d{4})\.txt$")

#: Task slot to (negative character, positive character). Pairs were chosen for shape
#: similarity from the character list alone, before any model was fitted.
TASK_SLOTS = {
    1: ("u", "v"),
    2: ("o", "a"),
    3: ("m", "n"),
}
TASK_NAMES = {slot: f"{first}-vs-{second}" for slot, (first, second) in TASK_SLOTS.items()}
CHARACTER_TO_SLOT = {
    character: (slot, POSITIVE_LABEL if index else NEGATIVE_LABEL)
    for slot, pair in TASK_SLOTS.items()
    for index, character in enumerate(pair)
}

SAMPLES_ROOT = Path("samples")


@dataclass(frozen=True)
class Sample:
    """One character recording. Each recording is its own observational unit."""

    path: Path
    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    character: str = ""
    task_name: str = ""


@dataclass(frozen=True)
class AuditRow:
    """Structural checks for one recording."""

    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    character: str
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


def read_labels(dataset_root: Path) -> dict[str, str]:
    """Map recording ids to ``A`` or ``B`` for every recording in a declared pair."""

    labels: dict[str, str] = {}
    for path in sorted((dataset_root / SAMPLES_ROOT).glob("*.txt")):
        match = SAMPLE_PATTERN.fullmatch(path.name)
        if match is None or match.group("character") not in CHARACTER_TO_SLOT:
            continue
        _, label = CHARACTER_TO_SLOT[match.group("character")]
        labels[path.stem] = label
    return labels


def index_samples(dataset_root: Path, tasks: list[int] | None = None) -> list[Sample]:
    """Index every recording whose character belongs to a declared pair."""

    samples: list[Sample] = []
    for path in sorted((dataset_root / SAMPLES_ROOT).glob("*.txt")):
        match = SAMPLE_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unrecognized recording name: {path}")
        character = match.group("character")
        if character not in CHARACTER_TO_SLOT:
            continue
        slot, label = CHARACTER_TO_SLOT[character]
        if tasks is not None and slot not in tasks:
            continue
        samples.append(
            Sample(
                path=path,
                subject_id=path.stem,
                task_id=slot,
                repetition_id=int(match.group("index")),
                label=label,
                character=character,
                task_name=TASK_NAMES[slot],
            )
        )
    if len({sample.subject_id for sample in samples}) != len(samples):
        raise ValueError("Recording identifiers are not unique.")
    return sorted(samples, key=lambda item: (item.task_id, item.subject_id))


def read_source(path: Path) -> tuple[int, np.ndarray]:
    """Declared count on the first line and the five materialised columns."""

    with path.open("r", encoding="utf-8") as stream:
        declared = int(stream.readline().strip())
    points = np.loadtxt(path, dtype=np.float64, skiprows=1, ndmin=2)
    if points.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(f"{path}: expected five columns, got {points.shape}.")
    return declared, points


def to_internal(source: np.ndarray) -> np.ndarray:
    """Reorder into the internal convention, with no azimuth and no altitude.

    ``y`` is negated for the same reason as in the other tablet cohorts: tablet ``y`` grows
    upward while an image row grows downward, so without it every character is rendered upside
    down. The azimuth and altitude slots are zero-filled and no encoding that reads them is
    declared for this cohort.
    """

    rows = source.shape[0]
    return np.column_stack(
        (
            -source[:, 1],
            source[:, 0],
            source[:, 2],
            (source[:, 3] > 0).astype(np.float64),
            np.zeros(rows),
            np.zeros(rows),
            source[:, 4],
        )
    )


def load_svc(path: Path) -> tuple[int, np.ndarray]:
    """Declared point count and one repaired recording in internal order."""

    declared, source = read_source(path)
    points, _ = repair(to_internal(source))
    return declared, points


def audit_samples(samples: list[Sample], dataset_root: Path) -> pd.DataFrame:
    """Audit each recording and return one row per recording."""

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
                    task_id=sample.task_id,
                    repetition_id=sample.repetition_id,
                    label=sample.label,
                    character=sample.character,
                    relative_path=sample.path.relative_to(dataset_root).as_posix(),
                    declared_points=declared,
                    observed_points=int(source.shape[0]),
                    count_matches=declared == int(source.shape[0]),
                    finite=bool(np.all(np.isfinite(source))),
                    state_values_valid=bool(np.all(np.isin(source[:, 3], (0.0, 1.0)))),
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
