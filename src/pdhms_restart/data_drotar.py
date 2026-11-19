"""Drotar-Dobes dysgraphia indexing, loading and audit helpers.

Data of Drotar, P. and Dobes, M., *Dysgraphia detection through machine learning*,
Scientific Reports 10, 21541 (2020), as published by the authors at
<https://github.com/peet292929/Dysgraphia-detection-through-machine-learning>:
``dataSciRep_public.zip`` holds one directory per participant, each with one session
directory and one ``.svc`` recording, and ``data2_SciRep_pub.xlsx`` holds ``ID``, ``diag``,
``sex``, ``hand`` and ``age``.

This is the only cohort added in this project that carries **every** channel the nine
encodings need: a declared count on the first line, then ``x y timestamp pen_status azimuth
altitude pressure`` per sample, with an explicit contact flag, azimuth in tenths of a degree
over the full circle, altitude in tenths of a degree, and pressure on 1024 levels.

Two facts about the published files shape the cohort:

* **One recording per participant**, so there is no task axis. A raw recording spans several
  elicited tasks (letters, syllables, words, a sentence) and the published files give no
  task boundaries, so this study treats each recording as a single whole and reports no
  per-task comparison. The decision and its cost are recorded in ``PROTOCOL-drotar.md``.
* ``user00135`` holds two files, of which ``hw00001`` declares zero points and contains no
  data. Empty recordings are dropped, which leaves exactly one recording per participant.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import re

import numpy as np
import openpyxl
import pandas as pd

from .sampling import repair


POSITIVE_LABEL = "DYS"
NEGATIVE_LABEL = "TD"
LABEL_NAMES = {POSITIVE_LABEL: "dysgraphia", NEGATIVE_LABEL: "typical development"}

COLUMNS = ("y", "x", "timestamp", "state", "azimuth", "altitude", "pressure")
SOURCE_COLUMNS = ("x", "y", "timestamp", "pen_status", "azimuth", "altitude", "pressure")

TASK_SLOTS = {1: "whole-recording"}
TASK_NAMES = dict(TASK_SLOTS)

SVC_PATTERN = re.compile(r"^u(?P<subject>\d{5})s(?P<session>\d{5})_hw(?P<recording>\d{5})\.svc$")
SVC_ROOT = Path("raw") / "dataSciRep_public"
LABEL_WORKBOOK = (
    Path("Dysgraphia-detection-through-machine-learning-main") / "data2_SciRep_pub.xlsx"
)
SOURCE_LABELS = {"DYSGR": POSITIVE_LABEL, "0": NEGATIVE_LABEL}


@dataclass(frozen=True)
class Sample:
    """One Drotar-Dobes recording and its participant-level class label."""

    path: Path
    subject_id: str
    task_id: int
    repetition_id: int
    label: str
    source_task: int = 1
    task_name: str = "whole-recording"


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


def read_labels(dataset_root: Path) -> dict[str, str]:
    """Map zero-padded participant identifiers to ``DYS`` or ``TD``."""

    workbook = openpyxl.load_workbook(
        dataset_root / LABEL_WORKBOOK, read_only=True, data_only=True
    )
    rows = list(workbook.active.values)
    header = tuple(str(value).strip() for value in rows[0][:5])
    id_index = header.index("ID")
    diagnosis_index = header.index("diag")
    labels: dict[str, str] = {}
    for row in rows[1:]:
        if row[id_index] is None:
            continue
        subject_id = f"D{str(row[id_index]).strip().zfill(5)}"
        source = str(row[diagnosis_index]).strip()
        if source not in SOURCE_LABELS:
            raise ValueError(f"Unexpected diagnosis {source!r} for participant {subject_id}.")
        if subject_id in labels:
            raise ValueError(f"Duplicate participant identifier {subject_id!r}.")
        labels[subject_id] = SOURCE_LABELS[source]
    return labels


def read_source(path: Path) -> tuple[int, np.ndarray]:
    """Declared count and the seven raw columns; an empty recording yields no rows."""

    with path.open("r", encoding="utf-8") as stream:
        declared = int(stream.readline().strip())
    if declared == 0:
        return 0, np.zeros((0, len(SOURCE_COLUMNS)), dtype=np.float64)
    points = np.loadtxt(path, dtype=np.float64, skiprows=1, ndmin=2)
    if points.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(f"{path}: expected seven columns, got {points.shape}.")
    return declared, points


def to_internal(source: np.ndarray) -> np.ndarray:
    """Reorder raw Drotar columns into the convention the renderers expect.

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
            (source[:, 3] > 0).astype(np.float64),
            source[:, 4],
            source[:, 5],
            source[:, 6],
        )
    )


def index_samples(dataset_root: Path, tasks: list[int] | None = None) -> list[Sample]:
    """Index the one non-empty recording of every labelled participant."""

    labels = read_labels(dataset_root)
    if tasks is not None and 1 not in tasks:
        return []
    candidates: dict[str, list[Path]] = {}
    unparsed: list[Path] = []
    for path in sorted((dataset_root / SVC_ROOT).rglob("*.svc")):
        match = SVC_PATTERN.fullmatch(path.name)
        if match is None:
            unparsed.append(path)
            continue
        declared, _ = read_source(path)
        if declared == 0:
            continue
        candidates.setdefault(f"D{match.group('subject')}", []).append(path)
    if unparsed:
        raise ValueError(f"Unrecognized SVC names: {[str(path) for path in unparsed]}")
    samples: list[Sample] = []
    for subject_id, paths in candidates.items():
        if subject_id not in labels:
            raise ValueError(f"No metadata label for participant {subject_id}.")
        if len(paths) != 1:
            raise ValueError(f"{subject_id}: expected one non-empty recording, got {len(paths)}.")
        samples.append(
            Sample(
                path=paths[0],
                subject_id=subject_id,
                task_id=1,
                repetition_id=1,
                label=labels[subject_id],
                source_task=1,
                task_name=TASK_NAMES[1],
            )
        )
    return sorted(samples, key=lambda item: item.subject_id)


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
    return pd.DataFrame(rows).sort_values("subject_id")
