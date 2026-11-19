"""Addendum D3/D4: paper competitive protocol with new arms, stacking, and analysis on PaHaW."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import ENCODING_ORDER, N_JOBS, RUNS, SVM_SEARCH, save_json
from pdhms_restart.competitive_selection import run_competitive_unit
from stats import bootstrap_ci, descriptive, holm, paired_test, stratified_weights

OUT = RUNS / "pahaw"
TASK_SETS = {"literature_T234": [2, 3, 4], "all8": list(range(1, 9))}
CONFIG = {
    "encoding_order": ENCODING_ORDER,
    "task_sets": TASK_SETS,
    "method_order": ["lpq_static", "lpq_selected", "kinematic_svm", "resnet18_transfer",
                     "vit_PAT_global", "resnet18_PAT_global", "lpq_PAT_global"],
    "methods": {
        "lpq_static": {"learner": "svm", "feature_family": "lpq", "eligible_encodings": ["static"]},
        "lpq_selected": {"learner": "svm", "feature_family": "lpq", "eligible_encodings": "all9"},
        "kinematic_svm": {"learner": "svm", "feature_family": "kinematic", "eligible_encodings": ["kinematic"]},
        "resnet18_transfer": {"learner": "logistic", "feature_family": "transfer", "eligible_encodings": "all9"},
        "vit_PAT_global": {"learner": "logistic", "feature_family": "vit_global", "eligible_encodings": ["PAT_global"]},
        "resnet18_PAT_global": {"learner": "logistic", "feature_family": "r18_global", "eligible_encodings": ["PAT_global"]},
        "lpq_PAT_global": {"learner": "svm", "feature_family": "lpq_global", "eligible_encodings": ["PAT_global"]},
    },
    "svm_search": SVM_SEARCH,
    "logistic_search": {"c": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0], "penalty": "l2", "solver": "liblinear",
                        "class_weight": "balanced", "max_iter": 5000, "random_state": 20260908},
    "execution": {"inner_threads": 1},
}
PAPER_T234 = {"lpq_static": 0.6143, "lpq_selected": 0.6449, "kinematic_svm": 0.6279, "resnet18_transfer": 0.6021}
PAPER_ALL8 = {"lpq_static": 0.6330, "lpq_selected": 0.6166, "kinematic_svm": 0.5941, "resnet18_transfer": 0.6225}


def load(name: str) -> np.ndarray:
    with np.load(OUT / f"{name}.npz") as archive:
        return archive["features"].astype(np.float64)


def stack_unit(metadata: pd.DataFrame, matrix: np.ndarray, outer: dict, tasks: list[int], seed: int) -> list[dict]:
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        participants = sorted(metadata.subject_id.unique())
        label = metadata.drop_duplicates("subject_id").set_index("subject_id").label.eq("HD").astype(int)
        rows = {(s, t): i for i, (s, t) in enumerate(zip(metadata.subject_id, metadata.task_id, strict=True))}

        def probabilities(train_ids, predict_ids):
            out = np.full((len(predict_ids), len(tasks)), 0.5)
            for j, task in enumerate(tasks):
                train = [rows[(s, task)] for s in train_ids if (s, task) in rows]
                model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))
                model.fit(matrix[train], metadata.label.eq("HD").astype(int).to_numpy()[train])
                for i, s in enumerate(predict_ids):
                    if (s, task) in rows:
                        out[i, j] = model.predict_proba(matrix[[rows[(s, task)]]])[0, 1]
            return out

        train_ids = np.asarray(outer["train_subject_ids"])
        test_ids = list(outer["test_subject_ids"])
        y_train = label.loc[train_ids].to_numpy()
        oof = np.zeros((len(train_ids), len(tasks)))
        for inner_train, inner_test in StratifiedKFold(5, shuffle=True, random_state=seed).split(train_ids, y_train):
            oof[inner_test] = probabilities(list(train_ids[inner_train]), list(train_ids[inner_test]))
        meta = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(oof, y_train)
        test_meta = probabilities(list(train_ids), test_ids)
        prob = meta.predict_proba(test_meta)[:, 1]
        return [{"repeat": outer["repeat"], "outer_fold": outer["outer_fold"], "subject_id": s, "task_id": 0,
                 "y_true": int(label[s]), "y_pred": int(p >= 0.5), "y_score": float(p)} for s, p in zip(test_ids, prob, strict=True)]


def main() -> None:
    started = time.perf_counter()
    metadata = pd.read_csv(OUT / "metadata.csv", dtype={"subject_id": str})[["subject_id", "task_id", "repetition_id", "label"]]
    plan = json.loads((OUT / "selection_plan.json").read_text())
    families = {
        "lpq": {e: load(f"lpq_{e}") for e in ENCODING_ORDER},
        "kinematic": {"kinematic": load("kinematic83")},
        "transfer": {e: load(f"resnet18_{e}") for e in ENCODING_ORDER},
        "vit_global": {"PAT_global": load("vit_b_16_PAT_global")},
        "r18_global": {"PAT_global": load("resnet18_PAT_global")},
        "lpq_global": {"PAT_global": load("lpq_PAT_global")},
    }
    jobs = [(outer, OUT / "competitive" / f"r{outer['repeat']:02}_f{outer['outer_fold']:02}") for outer in plan["outer_splits"]]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=N_JOBS)(delayed(run_competitive_unit)(metadata, families, outer, CONFIG, str(path)) for outer, path in jobs)
    fusion = pd.DataFrame([row for _, path in jobs for row in json.loads((path / "result.json").read_text())["fusion_predictions"]])
    fusion = fusion.rename(columns={"score_pd": "y_score"})
    print(f"competitive done {time.perf_counter() - started:.0f}s", flush=True)

    stacked = []
    stack_sets = {"stack_vit_PAT_global": "vit_b_16_PAT_global", "stack_kinematic83": "kinematic83", "stack_lpq_static": "lpq_static"}
    for name, feature in stack_sets.items():
        matrix = load(feature)
        for task_set, tasks in TASK_SETS.items():
            with parallel_config(backend="loky", inner_max_num_threads=1):
                units = Parallel(n_jobs=N_JOBS)(delayed(stack_unit)(metadata, matrix, outer, tasks, 1000 + i)
                                                for i, outer in enumerate(plan["outer_splits"]))
            stacked.extend({**row, "method": name, "task_set": task_set} for unit in units for row in unit)
    predictions = pd.concat([fusion[["task_set", "method", "repeat", "outer_fold", "subject_id", "y_true", "y_pred", "y_score"]].assign(task_id=0),
                             pd.DataFrame(stacked)], ignore_index=True)
    predictions.to_csv(OUT / "participant_predictions.csv", index=False)
    print(f"stacking done {time.perf_counter() - started:.0f}s", flush=True)

    participants = sorted(predictions.subject_id.unique())
    labels = predictions.drop_duplicates("subject_id").set_index("subject_id").loc[participants, "y_true"].to_numpy()
    cells = [(r, 0) for r in range(1, 6)]
    weights = stratified_weights(labels, 10_000, 20261201)
    absolute = []
    for (task_set, method), frame in predictions.groupby(["task_set", "method"], sort=False):
        value, low, high = bootstrap_ci(frame, weights, participants, cells)
        paper = (PAPER_T234 if task_set == "literature_T234" else PAPER_ALL8).get(method)
        absolute.append({"task_set": task_set, "method": method, "macro_f1": value, "ci_low": low, "ci_high": high,
                         "paper_macro_f1": paper, **{k: v for k, v in descriptive(frame, "y_score").items() if k != "macro_f1"}})
    absolute = pd.DataFrame(absolute)
    contrasts = []
    for task_set in TASK_SETS:
        current = predictions[predictions.task_set == task_set]
        pick = lambda m: current[current.method == m]
        family = [("stack_vit_PAT_global", ref) for ref in ("lpq_static", "lpq_selected", "kinematic_svm", "resnet18_transfer")]
        extra = [("vit_PAT_global", "resnet18_transfer"), ("resnet18_PAT_global", "resnet18_transfer"),
                 ("lpq_PAT_global", "lpq_selected"), ("stack_vit_PAT_global", "stack_kinematic83"),
                 ("stack_vit_PAT_global", "stack_lpq_static"), ("vit_PAT_global", "lpq_selected")]
        rows = [{"task_set": task_set, "family": "primary" if task_set == "literature_T234" else "secondary",
                 "contrast": f"{a} - {b}", **paired_test(pick(a), pick(b), participants, cells, 10_000, 20261210 + i, weights)}
                for i, (a, b) in enumerate(family)]
        adjusted = holm([r["p_value"] for r in rows])
        for r, p in zip(rows, adjusted, strict=True):
            r["p_holm"] = p
        rows += [{"task_set": task_set, "family": "descriptive", "contrast": f"{a} - {b}",
                  **paired_test(pick(a), pick(b), participants, cells, 10_000, 20261230 + i, weights), "p_holm": np.nan}
                 for i, (a, b) in enumerate(extra)]
        contrasts.extend(rows)
    contrasts = pd.DataFrame(contrasts)
    absolute.to_csv(OUT / "absolute.csv", index=False)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    save_json({"seconds": time.perf_counter() - started}, OUT / "p2_manifest.json")
    pd.set_option("display.width", 250)
    print(absolute.round(4).to_string(index=False))
    print(contrasts.round(4).to_string(index=False))


if __name__ == "__main__":
    import p2_pahaw_eval

    p2_pahaw_eval.main()
