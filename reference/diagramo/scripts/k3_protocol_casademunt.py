"""Addendum G, protocol C: every representation on the Casademunt 62/13 splits (T2, T3, T4).

Per task, the model is tuned on the 62 training participants with 3-fold participant CV and applied
to the 13 test participants; accuracy is reported per task and for the majority vote over T2-T4.
"""

from __future__ import annotations

import random
import time
import warnings

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from common import N_JOBS, RUNS, SVM_SEARCH, save_json
from k2_protocol_ours import LOGISTIC_SETS, SVM_SETS
from pdhms_restart.competitive_selection import make_candidate, candidate_names

OUT = RUNS / "compare"
DIAZ = RUNS / "diaz"
SEEDS = [17] + list(range(1, 11))
CONFIG = {"svm_search": SVM_SEARCH,
          "logistic_search": {"c": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "penalty": "l2", "solver": "liblinear",
                              "class_weight": "balanced", "max_iter": 5000, "random_state": 20260908}}


def split(labels: pd.Series, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The thesis split: shuffle healthy and PD id lists separately, take 7 H and 6 PD for test."""

    healthy = [s for s in labels.index if labels[s] == "TD"]
    parkinson = [s for s in labels.index if labels[s] == "HD"]
    random.Random(seed).shuffle(healthy)
    random.Random(seed).shuffle(parkinson)
    test = healthy[:7] + parkinson[:6]
    return np.asarray([s for s in labels.index if s not in test]), np.asarray(test)


def evaluate(name: str, seed: int) -> list[dict]:
    warnings.filterwarnings("ignore")
    cohort = pd.read_csv(DIAZ / "cohort.csv", dtype={"subject_id": str})
    labels = cohort.set_index("subject_id").label
    y = labels.eq("HD").astype(int)
    with np.load(DIAZ / f"features_{name}.npz") as archive:
        tensor = archive["features"].astype(np.float64)
    position = {s: i for i, s in enumerate(cohort.subject_id)}
    learner = "svm" if name in SVM_SETS else "logistic"
    names = candidate_names(learner, CONFIG)
    train_ids, test_ids = split(labels, seed)
    train = np.asarray([position[s] for s in train_ids])
    test = np.asarray([position[s] for s in test_ids])
    rows = []
    votes = np.zeros(len(test))
    for task in (2, 3, 4):
        X = tensor[:, task - 1, :]
        scores = []
        for index in range(len(names)):
            fold_scores = []
            for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(train, y.iloc[train]):
                model = make_candidate(learner, index, CONFIG).fit(X[train[a]], y.iloc[train[a]])
                fold_scores.append(accuracy_score(y.iloc[train[b]], model.predict(X[train[b]])))
            scores.append(float(np.mean(fold_scores)))
        best = int(np.argmax(scores))
        model = make_candidate(learner, best, CONFIG).fit(X[train], y.iloc[train])
        predicted = model.predict(X[test])
        votes += predicted
        rows.append({"representation": name, "split_seed": seed, "task": task, "candidate": names[best],
                     "accuracy": 100 * accuracy_score(y.iloc[test], predicted),
                     "f1_pd": 100 * f1_score(y.iloc[test], predicted, zero_division=0)})
    fused = (votes >= 2).astype(int)
    rows.append({"representation": name, "split_seed": seed, "task": 0, "candidate": "majority",
                 "accuracy": 100 * accuracy_score(y.iloc[test], fused),
                 "f1_pd": 100 * f1_score(y.iloc[test], fused, zero_division=0)})
    return rows


def main() -> None:
    started = time.perf_counter()
    representations = SVM_SETS + LOGISTIC_SETS
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=N_JOBS)(delayed(evaluate)(name, seed) for name in representations for seed in SEEDS)
    frame = pd.DataFrame([row for rows in results for row in rows])
    frame.to_csv(OUT / "protocolC_results.csv", index=False)
    pd.set_option("display.width", 250)
    thesis = frame[frame.split_seed == 17].pivot(index="representation", columns="task", values="accuracy")
    fresh = frame[frame.split_seed != 17].groupby(["representation", "task"]).accuracy.agg(["mean", "std"]).unstack("task")
    print("=== thesis split (seed 17), accuracy %"); print(thesis.round(2).to_string())
    print("=== ten fresh splits, accuracy %"); print(fresh.round(2).to_string())
    save_json({"seconds": time.perf_counter() - started}, OUT / "protocolC_manifest.json")


if __name__ == "__main__":
    import k3_protocol_casademunt

    k3_protocol_casademunt.main()
