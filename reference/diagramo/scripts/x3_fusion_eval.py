"""Addendum A2/A3: per-task vs early fusion of frozen ResNet18 minimap features, 4 rendering variants.

For each outer unit, every configuration (variant × fusion) is tuned on the three training-only
folds, scored there at participant level, refitted on the outer training set and applied to the
outer test participants. The configuration with the best inner participant macro F1 is recorded
as the nested choice before any test prediction is written.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import ENCODING_ORDER, FEATURES, N_JOBS, RUNS, load_json, load_metadata, save_json
from pdhms_restart.data import POSITIVE_LABEL
from pdhms_restart.nested_selection import macro_f1

OUT = RUNS / "x3_fusion"
VARIANTS = ["V0", "V1", "V2", "V3"]
FUSIONS = ["majority", "probability_mean", "early_fusion"]
C_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
TASKS = list(range(1, 15))


def logistic(c: float, impute: bool = False):
    steps = [SimpleImputer(strategy="mean")] if impute else []
    return make_pipeline(*steps, StandardScaler(), LogisticRegression(
        C=c, solver="liblinear", class_weight="balanced", max_iter=5000, random_state=20260908))


def load_features() -> dict:
    families = {}
    for variant in VARIANTS:
        families[variant] = {}
        for encoding in ENCODING_ORDER:
            stem = f"{encoding}_resnet18_imagenet1k_v1.npz" if variant == "V0" else f"{variant}__{encoding}_resnet18_imagenet1k_v1.npz"
            with np.load(FEATURES / stem) as archive:
                families[variant][encoding] = archive["features"].astype(np.float64)
    with np.load(FEATURES / "kinematic_features.npz") as archive:
        families["kinematic"] = {"kinematic": archive["features"].astype(np.float64)}
    return families


def child_matrix(metadata: pd.DataFrame, features: np.ndarray, children: list[str]) -> np.ndarray:
    dim = features.shape[1]
    matrix = np.full((len(children), len(TASKS) * dim), np.nan)
    position = {child: i for i, child in enumerate(children)}
    for row, (child, task) in enumerate(zip(metadata.subject_id, metadata.task_id, strict=True)):
        start = (int(task) - 1) * dim
        matrix[position[child], start:start + dim] = features[row]
    return matrix


def per_task_config(metadata, truth, features_by_encoding, outer):
    """Tune per-task logistic models; return inner OOF per child, choice and test predictions."""

    subjects, tasks = metadata.subject_id.to_numpy(), metadata.task_id.to_numpy()
    folds = outer["tuning_folds"]
    tuned = {}
    for encoding, matrix in features_by_encoding.items():
        task_choice, oof = {}, []
        for task in TASKS:
            in_task = tasks == task
            scores, fold_outputs = [], []
            for c in C_GRID:
                fold_scores, outputs = [], []
                for fold in folds:
                    train = np.flatnonzero(in_task & np.isin(subjects, fold["train_subject_ids"]))
                    valid = np.flatnonzero(in_task & np.isin(subjects, fold["validation_subject_ids"]))
                    model = logistic(c).fit(matrix[train], truth[train])
                    probability = model.predict_proba(matrix[valid])[:, 1]
                    predicted = model.predict(matrix[valid])
                    fold_scores.append(macro_f1(truth[valid], predicted))
                    outputs.extend(zip(subjects[valid], predicted, probability, strict=True))
                scores.append(float(np.mean(fold_scores)))
                fold_outputs.append(outputs)
            best = int(np.argmax(scores))
            task_choice[task] = {"c": C_GRID[best], "score": scores[best]}
            oof.extend((child, task, int(p), float(q)) for child, p, q in fold_outputs[best])
        tuned[encoding] = {"score": float(np.mean([v["score"] for v in task_choice.values()])),
                           "tasks": task_choice, "oof": oof}
    encoding = max(features_by_encoding, key=lambda name: tuned[name]["score"])
    chosen = tuned[encoding]
    oof = pd.DataFrame(chosen["oof"], columns=["subject_id", "task_id", "y_pred", "probability"])
    child_truth = metadata.drop_duplicates("subject_id").set_index("subject_id").label.eq(POSITIVE_LABEL).astype(int)
    grouped = oof.groupby("subject_id").agg(vote=("y_pred", "mean"), prob=("probability", "mean"))
    inner_truth = child_truth.loc[grouped.index].to_numpy()
    inner = {"majority": macro_f1(inner_truth, (grouped.vote >= 0.5).astype(int).to_numpy()),
             "probability_mean": macro_f1(inner_truth, (grouped.prob >= 0.5).astype(int).to_numpy())}
    rows = []
    matrix = features_by_encoding[encoding]
    for task in TASKS:
        in_task = tasks == task
        train = np.flatnonzero(in_task & np.isin(subjects, outer["train_subject_ids"]))
        test = np.flatnonzero(in_task & np.isin(subjects, outer["test_subject_ids"]))
        model = logistic(chosen["tasks"][task]["c"]).fit(matrix[train], truth[train])
        rows.extend(zip(subjects[test], [task] * len(test), model.predict(matrix[test]),
                        model.predict_proba(matrix[test])[:, 1], strict=True))
    test = pd.DataFrame(rows, columns=["subject_id", "task_id", "y_pred", "probability"])
    fused = test.groupby("subject_id").agg(vote=("y_pred", "mean"), prob=("probability", "mean"))
    predictions = {"majority": [(c, int(v >= 0.5), float(v)) for c, v in fused.vote.items()],
                   "probability_mean": [(c, int(p >= 0.5), float(p)) for c, p in fused.prob.items()]}
    return encoding, inner, predictions, {e: t["score"] for e, t in tuned.items()}


def early_config(metadata, truth, features_by_encoding, outer, children):
    child_truth = metadata.drop_duplicates("subject_id").set_index("subject_id").label.eq(POSITIVE_LABEL).astype(int)
    y = child_truth.loc[children].to_numpy()
    index = {child: i for i, child in enumerate(children)}
    folds = outer["tuning_folds"]
    results = {}
    for encoding, features in features_by_encoding.items():
        matrix = child_matrix(metadata, features, children)
        best = (-1.0, None, None)
        for c in C_GRID:
            fold_scores, pooled_truth, pooled_pred = [], [], []
            for fold in folds:
                train = [index[s] for s in fold["train_subject_ids"]]
                valid = [index[s] for s in fold["validation_subject_ids"]]
                predicted = logistic(c, impute=True).fit(matrix[train], y[train]).predict(matrix[valid])
                fold_scores.append(macro_f1(y[valid], predicted))
                pooled_truth.extend(y[valid]); pooled_pred.extend(predicted)
            score = float(np.mean(fold_scores))
            if score > best[0]:
                best = (score, c, macro_f1(np.asarray(pooled_truth), np.asarray(pooled_pred)))
        results[encoding] = {"score": best[0], "c": best[1], "pooled": best[2], "matrix": matrix}
    encoding = max(features_by_encoding, key=lambda name: results[name]["score"])
    chosen = results[encoding]
    train = [index[s] for s in outer["train_subject_ids"]]
    test = [index[s] for s in outer["test_subject_ids"]]
    model = logistic(chosen["c"], impute=True).fit(chosen["matrix"][train], y[train])
    probability = model.predict_proba(chosen["matrix"][test])[:, 1]
    predicted = model.predict(chosen["matrix"][test])
    rows = [(children[i], int(p), float(q)) for i, p, q in zip(test, predicted, probability, strict=True)]
    return encoding, chosen["pooled"], rows, {e: r["score"] for e, r in results.items()}


def run_unit(metadata: pd.DataFrame, families: dict, outer: dict, destination: str) -> str:
    path = Path(destination)
    if path.exists():
        return destination
    with threadpool_limits(1):
        truth = metadata.label.eq(POSITIVE_LABEL).to_numpy(dtype=np.int8)
        children = sorted(metadata.subject_id.unique())
        configs, predictions = [], []
        for variant in [*VARIANTS, "kinematic"]:
            if variant != "kinematic":
                encoding, inner, test, scores = per_task_config(metadata, truth, families[variant], outer)
                for fusion in ("majority", "probability_mean"):
                    configs.append({"variant": variant, "fusion": fusion, "encoding": encoding,
                                    "inner_participant_macro_f1": inner[fusion], "encoding_scores": scores})
                    predictions.extend({"variant": variant, "fusion": fusion, "encoding": encoding, "subject_id": c,
                                        "y_pred": p, "y_score": s} for c, p, s in test[fusion])
            encoding, inner, test, scores = early_config(metadata, truth, families[variant], outer, children)
            configs.append({"variant": variant, "fusion": "early_fusion", "encoding": encoding,
                            "inner_participant_macro_f1": inner, "encoding_scores": scores})
            predictions.extend({"variant": variant, "fusion": "early_fusion", "encoding": encoding, "subject_id": c,
                                "y_pred": p, "y_score": s} for c, p, s in test)
        eligible = [c for c in configs if c["variant"] != "kinematic"]
        best = max(eligible, key=lambda c: c["inner_participant_macro_f1"])
        result = {"repeat": outer["repeat"], "outer_fold": outer["outer_fold"], "configs": configs,
                  "nested_choice": {"variant": best["variant"], "fusion": best["fusion"]},
                  "predictions": predictions}
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(result) + "\n", encoding="utf-8")
    partial.replace(path)
    return destination


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata()[["subject_id", "task_id", "label"]]
    plan = load_json(RUNS / "e2_nested_selection" / "selection_plan.json")
    families = load_features()
    jobs = [(outer, OUT / "units" / f"r{outer['repeat']:02}_f{outer['outer_fold']:02}.json") for outer in plan["outer_splits"]]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        generator = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
            delayed(run_unit)(metadata, families, outer, str(path)) for outer, path in jobs)
        for count, path in enumerate(generator, 1):
            print(f"{count}/{len(jobs)} {Path(path).stem} {time.perf_counter() - started:.0f}s", flush=True)
    child_truth = metadata.drop_duplicates("subject_id").set_index("subject_id").label.eq(POSITIVE_LABEL).astype(int)
    rows, configs = [], []
    for path in sorted((OUT / "units").glob("*.json")):
        unit = json.loads(path.read_text(encoding="utf-8"))
        key = {"repeat": unit["repeat"], "outer_fold": unit["outer_fold"]}
        for row in unit["predictions"]:
            rows.append({**key, **row, "y_true": int(child_truth[row["subject_id"]])})
            choice = unit["nested_choice"]
            if row["variant"] == choice["variant"] and row["fusion"] == choice["fusion"]:
                rows.append({**key, **row, "variant": "nested", "fusion": "best_inner",
                             "y_true": int(child_truth[row["subject_id"]])})
        configs.extend({**key, **{k: v for k, v in c.items() if k != "encoding_scores"},
                        "chosen": c["variant"] == unit["nested_choice"]["variant"] and c["fusion"] == unit["nested_choice"]["fusion"]}
                       for c in unit["configs"])
    pd.DataFrame(rows).to_csv(OUT / "participant_predictions.csv", index=False)
    pd.DataFrame(configs).to_csv(OUT / "configs.csv", index=False)
    save_json({"seconds": time.perf_counter() - started, "units": len(jobs)}, OUT / "manifest.json")


if __name__ == "__main__":
    main()
