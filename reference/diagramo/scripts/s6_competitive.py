"""E3: static LPQ, selected-encoding LPQ, kinematic SVM and frozen ResNet18 transfer."""

from __future__ import annotations

import json
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from common import ENCODING_ORDER, FEATURES, N_JOBS, RUNS, SVM_SEARCH, load_json, load_lpq, load_metadata, save_json
from pdhms_restart.competitive_selection import run_competitive_unit

OUT = RUNS / "e3_competitive"
CONFIG = {
    "encoding_order": ENCODING_ORDER,
    "task_sets": {"all14": list(range(1, 15)), "graphomotor": list(range(4, 14)), "writing_drawing": [1, 2, 3, 14]},
    "method_order": ["lpq_static", "lpq_selected", "kinematic_svm", "resnet18_transfer"],
    "methods": {
        "lpq_static": {"learner": "svm", "feature_family": "lpq", "eligible_encodings": ["static"]},
        "lpq_selected": {"learner": "svm", "feature_family": "lpq", "eligible_encodings": "all9"},
        "kinematic_svm": {"learner": "svm", "feature_family": "kinematic", "eligible_encodings": ["kinematic"]},
        "resnet18_transfer": {"learner": "logistic", "feature_family": "transfer", "eligible_encodings": "all9"},
    },
    "svm_search": SVM_SEARCH,
    "logistic_search": {"c": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "penalty": "l2", "solver": "liblinear",
                        "class_weight": "balanced", "max_iter": 5000, "random_state": 20260908},
    "execution": {"inner_threads": 1},
}


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata()[["subject_id", "task_id", "repetition_id", "label"]]
    plan = load_json(RUNS / "e2_nested_selection" / "selection_plan.json")
    with np.load(FEATURES / "kinematic_features.npz") as archive:
        kinematic = archive["features"].astype(np.float64)
    transfer = {}
    for encoding in ENCODING_ORDER:
        with np.load(FEATURES / f"{encoding}_resnet18_imagenet1k_v1.npz") as archive:
            transfer[encoding] = archive["features"].astype(np.float64)
    families = {"lpq": {encoding: load_lpq(encoding) for encoding in ENCODING_ORDER},
                "kinematic": {"kinematic": kinematic}, "transfer": transfer}
    jobs = [(outer, OUT / "units" / f"r{outer['repeat']:02}_f{outer['outer_fold']:02}") for outer in plan["outer_splits"]]
    jobs = [(outer, unit) for outer, unit in jobs if not (unit / "result.json").exists()]
    print(f"{len(jobs)} units pending", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        generator = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
            delayed(run_competitive_unit)(metadata, families, outer, CONFIG, str(unit)) for outer, unit in jobs)
        for count, path in enumerate(generator, 1):
            print(f"{count}/{len(jobs)} {Path(path).parent.name} {time.perf_counter() - started:.0f}s", flush=True)
    task, fusion, selections = [], [], []
    for path in sorted((OUT / "units").glob("*/result.json")):
        unit = json.loads(path.read_text(encoding="utf-8"))
        task.extend(unit["task_predictions"])
        fusion.extend(unit["fusion_predictions"])
        selections.extend({"repeat": unit["repeat"], "outer_fold": unit["outer_fold"],
                           **{k: v for k, v in row.items() if k not in ("tasks", "encoding_scores")}}
                          for row in unit["selections"])
    pd.DataFrame(task).to_csv(OUT / "task_predictions.csv.gz", index=False)
    pd.DataFrame(fusion).to_csv(OUT / "fusion_predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(OUT / "selections.csv", index=False)
    save_json({"seconds": time.perf_counter() - started, "config": CONFIG}, OUT / "manifest.json")


if __name__ == "__main__":
    main()
