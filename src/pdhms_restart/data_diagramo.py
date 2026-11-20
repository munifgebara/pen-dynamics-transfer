"""DiaGraMo indexing, loading and audit helpers.

Data of the DiaGraMo project, Zenodo record 21236910 (July 2026 edition), a cohort of
children assessed for handwriting difficulties on a Wacom Cintiq 16. The archive holds
4,000 raw ``.svc`` recordings over 16 elicited tasks plus a cognitive-test table with the
group label and the project's own exclusion flags.

This is the second cohort of the study that carries **every** channel the nine encodings
need, and by far the largest: 273 children with at least one recording, 3,796 recordings,
14 task slots after merging the two grade-specific pairs.

Three things differ from the other readers and are declared in ``PROTOCOL-diagramo.md``:

* **Source column order.** DiaGraMo writes ``x, y, time_s, pen_status, azimuth_deg,
  tilt_deg, pressure`` — the column order of the dataset authors' ``handwriting-sample``
  1.0.6 reader. Time is in seconds and azimuth in whole degrees, so both are rescaled here
  rather than in any renderer.
* **Vertical axis.** Tablet ``y`` grows upward, so it is negated on load, exactly as in
  ``data_drotar`` for the other Wacom cohort. Without it every rendering is mirrored top to
  bottom; the writing tasks make this visible by eye.
* **Grade pairs.** Tasks 3/4 (dictation) and 15/16 (copy) are the grade-3 and grade-4
  versions of one task, so they share a slot and each child has at most one recording per
  slot. Six participant ids appear among the recordings but not in the cognitive table and
  are excluded by :func:`read_labels`.

An earlier, independent study of this same collection is kept in ``reference/diagramo/``.
Its participant and recording counts are reproduced here, which is the cross-check that the
reader speaks the dialect correctly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import re

import numpy as np
import pandas as pd

from .sampling import repair


POSITIVE_LABEL = "HD"
NEGATIVE_LABEL = "TD"
LABEL_NAMES = {
    NEGATIVE_LABEL: "typical handwriting development",
    POSITIVE_LABEL: "handwriting disabilities",
}

COLUMNS = ("y", "x", "timestamp", "state", "azimuth", "altitude", "pressure")
SOURCE_COLUMNS = ("x", "y", "time_s", "pen_status", "azimuth_deg", "tilt_deg", "pressure")

SVC_PATTERN = re.compile(
    r"^(?P<subject>[A-Z]+\d+)_TSK(?P<task>\d+)\(TA\)-(?P<name>.+)_(?P<version>\d+)\.svc$"
)

#: Slot to (source task numbers, name). Slots follow the original task order.
TASK_SLOTS = {
    1: ((1,), "RCFT-recognition"),
    2: ((2,), "RCFT-recall"),
    3: ((3, 4), "dictation"),
    4: ((5,), "big-spiral-fast"),
    5: ((6,), "small-spiral-fast"),
    6: ((7,), "saw-fast"),
    7: ((8,), "upper-loops-fast"),
    8: ((9,), "lower-loops-fast"),
    9: ((10,), "rainbow-fast"),
    10: ((11,), "combined-loops-fast"),
    11: ((12,), "small-spiral-precise"),
    12: ((13,), "lower-loops-precise"),
    13: ((14,), "combined-loops-precise"),
    14: ((15, 16), "copy"),
}
SOURCE_TO_SLOT = {source: slot for slot, (sources, _) in TASK_SLOTS.items() for source in sources}
TASK_NAMES = {slot: name for slot, (_, name) in TASK_SLOTS.items()}

#: Task slots that elicit a fixed graphomotor figure, where the target shape is imposed by
#: the task rather than chosen by the child. Declared here because the study reports it as a
#: task subset, not because any runner treats it specially.
GRAPHOMOTOR_SLOTS = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
#: Task slots whose content is writing or recalled drawing, where the produced shape varies.
WRITING_SLOTS = (1, 2, 3, 14)

COGNITIVE_CSV = Path("data/processed_data/cognitive_test_data/cognitiveTestCSV2data_cleaned.csv")
SVC_ROOT = Path("data/raw_data/handwriting_data/data_SVC")


@dataclass(frozen=True)
class Sample:
    """One DiaGraMo recording and its participant-level class label."""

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


def read_participants(dataset_root: Path) -> pd.DataFrame:
    """Participants retained by the dataset's own exclusion flags, one row each."""

    table = pd.read_csv(dataset_root / COGNITIVE_CSV, sep=";", low_memory=False)
    table = table.drop_duplicates("id_participant", keep="first")
    retained = table[(table["flag_to_omit_total"] == 0) & table["group"].isin([0, 1])].copy()
    retained["label"] = np.where(retained["group"] == 1, POSITIVE_LABEL, NEGATIVE_LABEL)
    return retained.rename(columns={"id_participant": "subject_id"})


def read_labels(dataset_root: Path) -> dict[str, str]:
    """Map retained participant ids to ``HD`` or ``TD``."""

    participants = read_participants(dataset_root)
    return dict(zip(participants["subject_id"].astype(str), participants["label"], strict=True))


def index_samples(dataset_root: Path, tasks: list[int] | None = None) -> list[Sample]:
    """Index every SVC recording of a retained participant, one per task slot."""

    labels = read_labels(dataset_root)
    samples: list[Sample] = []
    unparsed: list[Path] = []
    for path in sorted((dataset_root / SVC_ROOT).rglob("*.svc")):
        match = SVC_PATTERN.fullmatch(path.name)
        if match is None:
            unparsed.append(path)
            continue
        subject_id = match.group("subject")
        if subject_id not in labels:
            continue
        source_task = int(match.group("task"))
        slot = SOURCE_TO_SLOT[source_task]
        if tasks is not None and slot not in tasks:
            continue
        samples.append(
            Sample(
                path=path,
                subject_id=subject_id,
                task_id=slot,
                repetition_id=int(match.group("version")),
                label=labels[subject_id],
                source_task=source_task,
                task_name=TASK_NAMES[slot],
            )
        )
    if unparsed:
        raise ValueError(f"Unrecognized SVC names: {[str(path) for path in unparsed]}")
    keys = [(sample.subject_id, sample.task_id) for sample in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("More than one recording for a participant/task slot.")
    return sorted(samples, key=lambda item: (item.task_id, item.subject_id, item.repetition_id))


def read_source(path: Path) -> tuple[int, np.ndarray]:
    """Declared count on the first line and the seven raw DiaGraMo columns."""

    with path.open("r", encoding="utf-8") as stream:
        declared = int(stream.readline().strip())
    points = np.loadtxt(path, dtype=np.float64, skiprows=1, ndmin=2)
    if points.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(f"{path}: expected seven columns, got {points.shape}.")
    return declared, points


def to_internal(source: np.ndarray) -> np.ndarray:
    """Reorder and rescale DiaGraMo columns into the internal convention.

    Seconds become milliseconds and whole degrees become tenths, both because
    ``kinematic_features`` and the azimuth centring assume those units. ``y`` is negated so
    that the rendered image is not mirrored: tablet ``y`` grows upward.
    """

    return np.column_stack(
        (
            -source[:, 1],
            source[:, 0],
            source[:, 2] * 1000.0,
            (source[:, 3] > 0).astype(np.float64),
            source[:, 4] * 10.0,
            source[:, 5],
            source[:, 6],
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
                    source_task=sample.source_task,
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
    return pd.DataFrame(rows).sort_values(["task_id", "subject_id", "repetition_id"])
