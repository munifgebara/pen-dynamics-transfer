"""Shared paths, cohort registry and fixed configuration for the PDM2 runners.

Everything a runner needs to know about a cohort lives in :data:`COHORTS`: where it was
extracted, which reader module speaks its dialect, which of the paper's nine encodings its
channels permit, and which class code is positive. Adding a cohort means adding a reader and
one entry here; no runner changes.

The validation design, the SVM grid and the seeds are the ones the VISAPP paper declares,
with fresh master seeds for this project. Seeds are fixed here rather than per script so
that a screening run and its confirmation cannot accidentally share a split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from pdhms_restart import (
    data_chartraj, data_diagramo, data_drotar, data_pahaw, data_parkinsonhw, data_svc2004,
    data_zhu,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs"


def paper_dir() -> Path:
    """Where the LaTeX project lives.

    The paper has its own repository, so that Overleaf can sync it and co-authors can edit the
    prose there; this repository still generates the tables and the figure into it. The lookup
    order is an explicit ``PDM2_PAPER_DIR``, then the sibling checkout, then an in-tree ``paper/``
    for a clone that still carries one.
    """
    env = os.environ.get("PDM2_PAPER_DIR")
    if env:
        return Path(env)
    sibling = ROOT.parent / "handwriting-acquisition-floor-paper"
    if sibling.is_dir():
        return sibling
    return ROOT / "paper"

N_JOBS = 12

# --- the paper's search space and validation design -------------------------------------

SVM_SEARCH = {
    "linear_c": [0.01, 0.1, 1.0, 10.0, 100.0],
    "rbf_c": [0.1, 1.0, 10.0, 100.0],
    "rbf_gamma": ["scale", 0.0001, 0.001, 0.01],
    "class_weight": "balanced",
}
VALIDATION = {"master_seed": 20261119, "repeats": 5, "outer_folds": 5, "inner_folds": 3}
CONFIRMATION = {"master_seed": 20261219, "repeats": 5, "outer_folds": 5, "inner_folds": 3}
BOOTSTRAP = {"resamples": 10_000, "seed": 20261120}
RANDOMIZATION_SEED = 20261121
SELECTION_SEED = 20261122
CONTROL_SEEDS = {"circular_shift": 20261123, "joint_permutation": 20261124}

# --- encodings ---------------------------------------------------------------------------

#: Signal tuple per encoding key. An empty tuple is the static trace. Channel order is the
#: RGB assignment; the paper shows one assignment per triple is enough.
ENCODING_SIGNALS: dict[str, tuple[str, ...]] = {
    "static": (),
    "speed": ("speed",),
    "pressure": ("pressure",),
    "altitude": ("altitude",),
    "azimuth": ("azimuth",),
    "speed_pressure_altitude": ("speed", "pressure", "altitude"),
    "speed_pressure_azimuth": ("speed", "pressure", "azimuth"),
    "speed_altitude_azimuth": ("speed", "altitude", "azimuth"),
    "pressure_altitude_azimuth": ("pressure", "altitude", "azimuth"),
}

NINE_ENCODINGS = tuple(ENCODING_SIGNALS)

SHORT_NAMES = {
    "static": "static",
    "speed": "S",
    "pressure": "P",
    "altitude": "A",
    "azimuth": "Z",
    "speed_pressure_altitude": "SPA",
    "speed_pressure_azimuth": "SPZ",
    "speed_altitude_azimuth": "SAZ",
    "pressure_altitude_azimuth": "PAZ",
}


@dataclass(frozen=True)
class Cohort:
    """One dataset, its reader and the encodings its channels permit."""

    name: str
    title: str
    root: Path
    reader: ModuleType
    encodings: tuple[str, ...]
    positive_label: str
    negative_label: str
    tasks: tuple[int, ...]
    #: Display override for encoding keys whose channel is not what the key says.
    short_overrides: dict[str, str] = field(default_factory=dict)
    #: True when the cohort has participant-level labels and the paper's protocol applies.
    #: It says nothing about the population: Character Trajectories is a non-clinical cohort and
    #: still True, because its recordings carry a label the protocol can be evaluated against.
    #: Only SVC2004 is False, having no participant endpoint at all --- a forger and a genuine
    #: signer are not two groups of people. `CLINICAL_COHORTS` is built from this field.
    clinical: bool = True

    def short(self, encoding: str) -> str:
        """Short name used in tables."""

        return self.short_overrides.get(encoding, SHORT_NAMES[encoding])

    @property
    def signals(self) -> tuple[str, ...]:
        """Single-signal encodings this cohort permits, in declaration order."""

        return tuple(
            ENCODING_SIGNALS[encoding][0]
            for encoding in self.encodings
            if len(ENCODING_SIGNALS[encoding]) == 1
        )

    def load(self, sample: Any) -> np.ndarray:
        """Repaired recording of one sample in the internal column order."""

        if self.reader is data_parkinsonhw:
            return self.reader.load_svc(sample.path, sample.source_task)[1]
        return self.reader.load_svc(sample.path)[1]

    def visual_examples(self, samples: Sequence[Any], per_label: int = 2) -> list[Any]:
        """A few recordings per class and task, chosen deterministically by identifier."""

        chosen: list[Any] = []
        for task in sorted({sample.task_id for sample in samples}):
            for label in (self.negative_label, self.positive_label):
                matching = sorted(
                    (s for s in samples if s.task_id == task and s.label == label),
                    key=lambda s: s.subject_id,
                )
                chosen.extend(matching[:per_label])
        return chosen

    def images_dir(self, encoding: str) -> Path:
        return RUNS / self.name / "images" / encoding

    def features_dir(self) -> Path:
        return RUNS / self.name / "features"

    def step_dir(self, step: str) -> Path:
        """Where one step writes, without creating anything.

        Read-only callers use this. `out_dir` makes the directory, so a reader that calls it
        leaves an empty one behind and the run tree then claims a step that never ran.
        """

        return RUNS / self.name / step

    def out_dir(self, step: str) -> Path:
        """Same path as `step_dir`, created on demand. For the step that writes there."""

        path = self.step_dir(step)
        path.mkdir(parents=True, exist_ok=True)
        return path


PARKINSONHW = Cohort(
    name="parkinsonhw",
    title="ParkinsonHW (UCI 395) - Parkinson's disease, spiral drawing",
    root=DATA / "parkinsonhw395",
    reader=data_parkinsonhw,
    # No azimuth exists in this cohort, so no encoding that needs Z. GripAngle is stored in
    # the altitude slot, hence "altitude" here means the grip channel and is displayed as G.
    encodings=("static", "speed", "pressure", "altitude", "speed_pressure_altitude"),
    positive_label=data_parkinsonhw.POSITIVE_LABEL,
    negative_label=data_parkinsonhw.NEGATIVE_LABEL,
    tasks=(1, 2),
    short_overrides={"altitude": "G", "speed_pressure_altitude": "SPG"},
)

ZHU = Cohort(
    name="zhu",
    title="Zhu et al. 2025 - Parkinson's disease, finger drawing on a smartphone",
    root=DATA / "zhu2025" / "Dataset",
    reader=data_zhu,
    encodings=("static", "speed"),
    positive_label=data_zhu.POSITIVE_LABEL,
    negative_label=data_zhu.NEGATIVE_LABEL,
    tasks=(1, 2),
)

DROTAR = Cohort(
    name="drotar",
    title="Drotar-Dobes - dysgraphia in children, full channel set",
    root=DATA / "drotar",
    reader=data_drotar,
    encodings=NINE_ENCODINGS,
    positive_label=data_drotar.POSITIVE_LABEL,
    negative_label=data_drotar.NEGATIVE_LABEL,
    tasks=(1,),
)

SVC2004 = Cohort(
    name="svc2004",
    title="SVC2004 Task 2 - signature verification, pipeline regression only",
    root=DATA / "svc2004",
    reader=data_svc2004,
    encodings=NINE_ENCODINGS,
    positive_label=data_svc2004.POSITIVE_LABEL,
    negative_label=data_svc2004.NEGATIVE_LABEL,
    tasks=(1,),
    clinical=False,
)

DIAGRAMO = Cohort(
    name="diagramo",
    title="DiaGraMo - handwriting difficulties in children, full channel set",
    root=DATA / "diagramo" / "DiaGraMo-project",
    reader=data_diagramo,
    encodings=NINE_ENCODINGS,
    positive_label=data_diagramo.POSITIVE_LABEL,
    negative_label=data_diagramo.NEGATIVE_LABEL,
    tasks=tuple(data_diagramo.TASK_SLOTS),
)

#: Declared task subsets of DiaGraMo: the one cohort that elicits both kinds of task under a
#: single acquisition setup. Used by the competitive and confirmation runners.
DIAGRAMO_TASK_SETS = {
    "all14": tuple(data_diagramo.TASK_SLOTS),
    "graphomotor": data_diagramo.GRAPHOMOTOR_SLOTS,
    "writing": data_diagramo.WRITING_SLOTS,
}

CHARTRAJ = Cohort(
    name="chartraj",
    title="UCI Character Trajectories - character identity, one writer, non-clinical",
    root=DATA / "chartraj",
    reader=data_chartraj,
    # Position and pen-tip force only: no azimuth, no altitude, so no triple encoding.
    encodings=("static", "speed", "pressure"),
    positive_label=data_chartraj.POSITIVE_LABEL,
    negative_label=data_chartraj.NEGATIVE_LABEL,
    tasks=tuple(data_chartraj.TASK_SLOTS),
)

PAHAW = Cohort(
    name="pahaw",
    title="PaHaW - Parkinson's disease, the cohort of the VISAPP 2027 paper",
    # The one cohort read from outside `data/`, and deliberately absent from the read-only
    # `datasets/` junction: PaHaW came to the VISAPP 2027 work under a signed licence and stays
    # where it was signed for. Do not "fix" this to DATA / "pahaw"; the recordings are not there.
    root=Path(r"C:\Users\munif\Searches\datasets\PaHaW"),
    reader=data_pahaw,
    encodings=NINE_ENCODINGS,
    positive_label=data_pahaw.POSITIVE_LABEL,
    negative_label=data_pahaw.NEGATIVE_LABEL,
    tasks=(1, 2, 3, 4, 5, 6, 7, 8),
)

COHORTS: dict[str, Cohort] = {
    cohort.name: cohort
    for cohort in (SVC2004, CHARTRAJ, PARKINSONHW, ZHU, DROTAR, DIAGRAMO, PAHAW)
}

CLINICAL_COHORTS = tuple(name for name, cohort in COHORTS.items() if cohort.clinical)


# --- small helpers -----------------------------------------------------------------------


def save_json(value: object, path: Path) -> None:
    """Write JSON atomically, refusing NaN so a broken number cannot be archived."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metadata(cohort: Cohort) -> pd.DataFrame:
    return pd.read_csv(cohort.features_dir() / "metadata.csv", dtype={"subject_id": str})


def load_features(cohort: Cohort, name: str) -> np.ndarray:
    with np.load(cohort.features_dir() / f"{name}.npz", allow_pickle=False) as archive:
        return archive["features"].astype(np.float64)


def feature_name(encoding: str, descriptor: str = "lpq_rgb") -> str:
    return f"{encoding}_{descriptor}"


def resolve_cohorts(argv: Sequence[str]) -> list[Cohort]:
    """Cohorts named on the command line, or every cohort when none is named."""

    names = [value for value in argv if not value.startswith("-")]
    if not names:
        return list(COHORTS.values())
    unknown = [name for name in names if name not in COHORTS]
    if unknown:
        raise SystemExit(f"Unknown cohort(s): {unknown}. Known: {sorted(COHORTS)}")
    return [COHORTS[name] for name in names]
