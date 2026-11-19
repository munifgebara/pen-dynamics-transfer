"""Shared paths, configuration and small helpers for the DiaGraMo runners."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "data" / "DiaGraMo-project"
RUNS = ROOT / "runs"
FEATURES = RUNS / "features"
KEYS = ["subject_id", "task_id", "repetition_id"]
TASKS = list(range(1, 15))
N_JOBS = 16

ENCODING_ORDER = [
    "static", "speed", "pressure", "altitude", "azimuth",
    "speed_pressure_altitude", "speed_pressure_azimuth",
    "speed_altitude_azimuth", "pressure_altitude_azimuth",
]
SIGNAL_CHANNELS = {
    "speed": ("speed",), "pressure": ("pressure",), "altitude": ("altitude",), "azimuth": ("azimuth",),
    "speed_pressure_altitude": ("speed", "pressure", "altitude"),
    "speed_pressure_azimuth": ("speed", "pressure", "azimuth"),
    "speed_altitude_azimuth": ("speed", "altitude", "azimuth"),
    "pressure_altitude_azimuth": ("pressure", "altitude", "azimuth"),
}
SHORT = {"static": "static", "speed": "S", "pressure": "P", "altitude": "A", "azimuth": "Z",
         "speed_pressure_altitude": "SPA", "speed_pressure_azimuth": "SPZ",
         "speed_altitude_azimuth": "SAZ", "pressure_altitude_azimuth": "PAZ"}

SVM_SEARCH = {"linear_c": [0.01, 0.1, 1.0, 10.0, 100.0], "rbf_c": [0.1, 1.0, 10.0, 100.0],
              "rbf_gamma": ["scale", 0.0001, 0.001, 0.01], "class_weight": "balanced"}
VALIDATION = {"master_seed": 20260907, "repeats": 5, "outer_folds": 5, "inner_folds": 3}


def save_json(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metadata() -> pd.DataFrame:
    return pd.read_csv(FEATURES / "metadata.csv", dtype={"subject_id": str})


def load_lpq(encoding: str) -> np.ndarray:
    with np.load(FEATURES / f"{encoding}_lpq_rgb.npz", allow_pickle=False) as archive:
        return archive["features"].astype(np.float64)
