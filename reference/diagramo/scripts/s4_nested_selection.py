"""E2: training-only encoding selection, fusion-rule selection and spatial controls."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from common import ENCODING_ORDER, FEATURES, N_JOBS, RUNS, SVM_SEARCH, load_json, load_lpq, load_metadata, save_json
from pdhms_restart.nested_selection import build_selection_plan, run_unit

OUT = RUNS / "e2_nested_selection"
METHODS = ["circular_shift", "joint_permutation"]
SEEDS = [20260909, 20260910, 20260911]
CONFIG = {
    "svm_search": SVM_SEARCH,
    "validation": {"master_seed": 20260908, "meta_folds": 3, "tuning_folds": 3,
                   "fusion_order": ["majority_vote_all8", "calibrated_mean_all8", "calibrated_reliability_weighted_all8"]},
    "execution": {"inner_threads": 1},
}


def control_features(method: str, seed: int) -> dict[str, np.ndarray]:
    result = {}
    for encoding in ENCODING_ORDER[1:]:
        with np.load(FEATURES / f"{encoding}__{method}__seed{seed}_lpq_rgb.npz") as archive:
            result[encoding] = archive["features"].astype(np.float32)
    return result


def execute(metadata, features, plan, group, condition, seed):
    jobs = [(outer, OUT / "units" / group / f"r{outer['repeat']:02}_f{outer['outer_fold']:02}")
            for outer in plan["outer_splits"]]
    jobs = [(outer, unit) for outer, unit in jobs if not (unit / "result.json").exists()]
    started = time.perf_counter()
    print(f"{group}: {len(jobs)} units pending", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        generator = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
            delayed(run_unit)(metadata, features, outer, CONFIG, str(unit), condition, seed) for outer, unit in jobs)
        for count, path in enumerate(generator, 1):
            print(f"{group}: {count}/{len(jobs)} ({Path(path).parent.name}) {time.perf_counter() - started:.0f}s", flush=True)


def aggregate() -> None:
    task, fusion, selections = [], [], []
    for path in sorted((OUT / "units").glob("*/*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        task.extend(result["task_predictions"])
        fusion.extend(result["fusion_predictions"])
        context = {key: result[key] for key in ("repeat", "outer_fold", "condition", "control_seed")}
        selections.extend({**row, **context} for row in result["selections"])
    pd.DataFrame(task).to_csv(OUT / "task_predictions.csv.gz", index=False)
    pd.DataFrame(fusion).to_csv(OUT / "fusion_predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(OUT / "selections.csv", index=False)


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    metadata = load_metadata()[["subject_id", "task_id", "repetition_id", "label"]]
    plan_path = OUT / "selection_plan.json"
    if plan_path.exists():
        plan = load_json(plan_path)
    else:
        plan = build_selection_plan(metadata, load_json(RUNS / "cv_splits.json"), CONFIG)
        save_json(plan, plan_path)
    if phase in ("authentic", "all"):
        features = {encoding: load_lpq(encoding).astype(np.float32) for encoding in ENCODING_ORDER}
        execute(metadata, features, plan, "authentic", "authentic", 0)
    if phase in ("controls", "all"):
        for method in METHODS:
            for seed in SEEDS:
                execute(metadata, control_features(method, seed), plan, f"{method}_seed{seed}", method, seed)
    aggregate()


if __name__ == "__main__":
    main()
