"""Addendum G: put every representation on the same 72-participant, 8-task grid.

Writes runs/diaz/features_<key>.npz with a (72, 8, dim) tensor in runs/diaz/cohort.csv order, so
the Diaz evaluation script can score our representations too, and runs/compare/panel.json with the
list of keys.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import RUNS, save_json

PAHAW = RUNS / "pahaw"
DIAZ = RUNS / "diaz"
OURS = {
    "lpq_static": "lpq_static",
    "lpq_SAZ": "lpq_speed_altitude_azimuth",
    "lpq_PAT_global": "lpq_PAT_global",
    "vit_PAT_global": "vit_b_16_PAT_global",
    "resnet18_SAZ": "resnet18_speed_altitude_azimuth",
    "resnet18_PAT_global": "resnet18_PAT_global",
    "kinematic83": "kinematic83",
}


def main() -> None:
    metadata = pd.read_csv(PAHAW / "metadata.csv", dtype={"subject_id": str})
    cohort = pd.read_csv(DIAZ / "cohort.csv", dtype={"subject_id": str})
    position = {(s, t): i for i, (s, t) in enumerate(zip(metadata.subject_id, metadata.task_id, strict=True))}
    rows = [[position[(s, t)] for t in range(1, 9)] for s in cohort.subject_id]
    index = np.asarray(rows)
    for key, stem in OURS.items():
        with np.load(PAHAW / f"{stem}.npz") as archive:
            matrix = archive["features"]
        tensor = matrix[index.ravel()].reshape(len(cohort), 8, -1).astype(np.float32)
        np.savez_compressed(DIAZ / f"features_{key}.npz", features=tensor)
        print(key, tensor.shape, flush=True)
    labels_match = (cohort.label.to_numpy() ==
                    metadata.drop_duplicates("subject_id").set_index("subject_id").loc[cohort.subject_id, "label"].to_numpy()).all()
    if not labels_match:
        raise ValueError("Label mismatch between the PaHaW metadata and the Diaz cohort.")
    save_json({"keys": list(OURS) + ["velocity_inair", "velocity", "static"], "participants": len(cohort)},
              RUNS / "compare" / "panel.json")


if __name__ == "__main__":
    main()
