"""Addendum G, protocol A: every representation under the VISAPP protocol on the 72-participant cohort.

5 repeats x 5 participant folds, per-task hyperparameters tuned on three training-only folds,
majority vote over the task set. SVM for LPQ/kinematic features, L2 logistic for CNN features.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd

from common import N_JOBS, RUNS, SVM_SEARCH, save_json
from pdhms_restart.competitive_selection import run_competitive_unit
from pdhms_restart.evaluation import build_splits
from pdhms_restart.nested_selection import build_selection_plan
from stats import bootstrap_ci, descriptive, prepare, stratified_weights

OUT = RUNS / "compare"
DIAZ = RUNS / "diaz"
SVM_SETS = ["lpq_static", "lpq_SAZ", "lpq_PAT_global", "kinematic83"]
LOGISTIC_SETS = ["vit_PAT_global", "resnet18_SAZ", "resnet18_PAT_global", "velocity_inair", "velocity", "static"]
TASK_SETS = {"literature_T234": [2, 3, 4], "all8": list(range(1, 9))}


def config() -> dict:
    methods = {}
    for name in SVM_SETS + LOGISTIC_SETS:
        methods[name] = {"learner": "svm" if name in SVM_SETS else "logistic",
                         "feature_family": name, "eligible_encodings": ["single"]}
    return {"encoding_order": ["single"], "task_sets": TASK_SETS, "method_order": list(methods), "methods": methods,
            "svm_search": SVM_SEARCH,
            "logistic_search": {"c": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "penalty": "l2", "solver": "liblinear",
                                "class_weight": "balanced", "max_iter": 5000, "random_state": 20260908},
            "execution": {"inner_threads": 1}}


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = pd.read_csv(DIAZ / "cohort.csv", dtype={"subject_id": str})
    rows = [{"subject_id": s, "task_id": t, "repetition_id": 1, "label": l}
            for s, l in zip(cohort.subject_id, cohort.label, strict=True) for t in range(1, 9)]
    metadata = pd.DataFrame(rows).sort_values(["task_id", "subject_id"]).reset_index(drop=True)
    splits = build_splits(metadata, repeats=5, outer_folds=5, inner_folds=3, master_seed=20260907)
    plan = build_selection_plan(metadata, splits, {"validation": {"master_seed": 20260908, "meta_folds": 3, "tuning_folds": 3}})
    save_json(plan, OUT / "selection_plan.json")
    order = {(s, t): i for i, (s, t) in enumerate(zip(metadata.subject_id, metadata.task_id, strict=True))}
    index = np.asarray([order[(s, t)] for s in cohort.subject_id for t in range(1, 9)])
    families = {}
    for name in SVM_SETS + LOGISTIC_SETS:
        with np.load(DIAZ / f"features_{name}.npz") as archive:
            tensor = archive["features"]
        flat = tensor.reshape(len(cohort) * 8, -1).astype(np.float64)
        aligned = np.empty_like(flat)
        aligned[index] = flat
        families[name] = {"single": aligned}
    jobs = [(outer, OUT / "units" / f"r{outer['repeat']:02}_f{outer['outer_fold']:02}") for outer in plan["outer_splits"]]
    jobs = [(o, p) for o, p in jobs if not (p / "result.json").exists()]
    print(f"{len(jobs)} outer units", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=min(N_JOBS, 8))(delayed(run_competitive_unit)(metadata, families, outer, config(), str(path))
                                        for outer, path in jobs)
    fusion = pd.DataFrame([row for path in sorted((OUT / "units").glob("*/result.json"))
                           for row in json.loads(path.read_text())["fusion_predictions"]]).rename(columns={"score_pd": "y_score"})
    fusion["task_id"] = 0
    fusion.to_csv(OUT / "protocolA_participant_predictions.csv", index=False)
    participants = sorted(fusion.subject_id.unique())
    labels = fusion.drop_duplicates("subject_id").set_index("subject_id").loc[participants, "y_true"].to_numpy()
    cells = [(r, 0) for r in range(1, 6)]
    weights = stratified_weights(labels, 10_000, 20261301)
    summary = []
    for (task_set, method), frame in fusion.groupby(["task_set", "method"]):
        value, low, high = bootstrap_ci(frame, weights, participants, cells)
        summary.append({"task_set": task_set, "method": method, "macro_f1": value, "ci_low": low, "ci_high": high,
                        **{k: v for k, v in descriptive(frame, "y_score").items() if k != "macro_f1"}})
    table = pd.DataFrame(summary).sort_values(["task_set", "macro_f1"], ascending=[True, False])
    table.to_csv(OUT / "protocolA_summary.csv", index=False)
    save_json({"seconds": time.perf_counter() - started}, OUT / "protocolA_manifest.json")
    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    import k2_protocol_ours

    k2_protocol_ours.main()
