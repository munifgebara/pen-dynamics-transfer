"""Step 5 — Experiment 3: the four competitive pipelines on identical folds.

The paper's third experiment, repeated on each new cohort. Four arms, every one of them
tuned only on training participants and evaluated once per outer test fold, so the four are
compared on exactly the same participants in exactly the same folds:

1. ``lpq_static`` — the bare static trace, LPQ 768-D + SVM.
2. ``lpq_selected`` — minimaps, LPQ 768-D + SVM, encoding chosen inside training.
3. ``kinematic83`` — the 83 kinematic/pressure attributes + SVM.
4. ``resnet18_selected`` — minimaps, frozen ImageNet ResNet18 512-D + L2 logistic head,
   encoding chosen inside training.

Participant decisions are the majority vote over the available tasks, ties to the positive
class — fixed before fitting, as the paper fixes it.

    .venv/Scripts/python scripts/h5_competitive.py [cohort ...]
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BOOTSTRAP, ENCODING_SIGNALS, N_JOBS, RANDOMIZATION_SEED, SELECTION_SEED, SVM_SEARCH,
    Cohort, load_features, load_json, load_metadata, resolve_cohorts, save_json,
)
from h3_selection_controls import macro_f1, rows_of, tuning_folds  # noqa: E402
from stats import (  # noqa: E402
    bootstrap_ci, descriptive, holm, majority_fusion, paired_test, prepare, stratified_weights,
)

from pdhms_restart.evaluation import candidates_from_config, make_model  # noqa: E402


LOGISTIC_C = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
ARMS = ("lpq_static", "lpq_selected", "kinematic83", "resnet18_selected")
#: Addendum B: the confirmation also lets the training data choose the canvas geometry.
CONFIRMATION_ARMS = ARMS + ("lpq_selected_geo", "resnet18_selected_geo")


def logistic_models() -> list:
    return [
        make_pipeline(
            StandardScaler(),
            LogisticRegression(C=value, class_weight="balanced", max_iter=5000),
        )
        for value in LOGISTIC_C
    ]


def arm_inputs(cohort: Cohort, arm: str) -> tuple[dict[str, np.ndarray], list]:
    """Candidate feature matrices by name, and the model grid for this arm."""

    svm_models = [make_model(candidate) for candidate in candidates_from_config(SVM_SEARCH)]
    dynamic = [name for name in cohort.encodings if ENCODING_SIGNALS[name]]
    if arm == "lpq_static":
        return {"static": load_features(cohort, "V0_static_lpq_rgb")}, svm_models
    if arm == "lpq_selected":
        return {
            name: load_features(cohort, f"V0_{name}_lpq_rgb") for name in dynamic
        }, svm_models
    if arm == "kinematic83":
        return {"kinematic": load_features(cohort, "kinematic")}, svm_models
    if arm == "capture_artifact":
        # Addendum D: sampling period and clock origin only - neither can be a symptom.
        return {
            "capture_artifact": load_features(cohort, "acquisition_nuisance")[:, [0, 3]]
        }, svm_models
    if arm == "acquisition_nuisance":
        return {"acquisition_nuisance": load_features(cohort, "acquisition_nuisance")}, svm_models
    if arm == "resnet18_selected":
        return {
            name: load_features(cohort, f"V0_{name}_resnet18") for name in dynamic
        }, logistic_models()
    if arm == "resnet18_static":
        # Addendum C: the bare trace under this descriptor, which the baseline for a ResNet18
        # control has to be. The `lpq_static` arm is a different descriptor and a different grid.
        return {"static": load_features(cohort, "V0_static_resnet18")}, logistic_models()
    if arm in ("dinov2_selected", "dinov2_mean_selected"):
        # Addendum J: the same selection over the same minimaps, described by DINOv2 instead of
        # the 2015 backbone. "_mean" is J-sens 2, the one permitted pooling variant.
        suffix = "dinov2_mean" if arm.endswith("mean_selected") else "dinov2"
        return {
            name: load_features(cohort, f"V0_{name}_{suffix}") for name in dynamic
        }, logistic_models()
    if arm in ("dinov2_static", "dinov2_mean_static"):
        # The bare trace under the same descriptor. A margin is only a margin against this.
        suffix = "dinov2_mean" if arm.endswith("mean_static") else "dinov2"
        return {"static": load_features(cohort, f"V0_static_{suffix}")}, logistic_models()
    if arm in ("lpq_open", "dinov2_open"):
        # Correction J-2: the only arm in this study whose candidate set contains the bare trace.
        # It exists so that H18 - does the selector still want a minimap? - can fail. It feeds no
        # other hypothesis, no pooled estimate and no comparison with the floor.
        descriptor = "lpq_rgb" if arm == "lpq_open" else "dinov2"
        models = svm_models if arm == "lpq_open" else logistic_models()
        candidates = {"static": load_features(cohort, f"V0_static_{descriptor}")}
        candidates.update(
            {name: load_features(cohort, f"V0_{name}_{descriptor}") for name in dynamic}
        )
        return candidates, models
    if arm.startswith("lpq_null_"):
        # Addendum E: one null channel, one candidate, so no selection enters the comparison.
        return {arm: load_features(cohort, f"null_{arm.removeprefix('lpq_null_')}_lpq_rgb")}, svm_models
    if arm.startswith("resnet18_null_"):
        kind = arm.removeprefix("resnet18_null_")
        return {arm: load_features(cohort, f"null_{kind}_resnet18")}, logistic_models()
    if arm in ("resnet18_circular_shift", "resnet18_joint_permutation"):
        # Addendum C: the same control rasters the LPQ controls were computed on, same seeds,
        # described by the frozen backbone instead of LPQ.
        control = arm.removeprefix("resnet18_")
        return {
            name: load_features(cohort, f"{control}_{name}_resnet18") for name in dynamic
        }, logistic_models()
    if arm == "lpq_selected_geo":
        return {
            f"{geometry}_{name}": load_features(cohort, f"{geometry}_{name}_lpq_rgb")
            for geometry in ("V0", "V3")
            for name in dynamic
        }, svm_models
    if arm == "resnet18_selected_geo":
        return {
            f"{geometry}_{name}": load_features(cohort, f"{geometry}_{name}_resnet18")
            for geometry in ("V0", "V3")
            for name in dynamic
        }, logistic_models()
    raise ValueError(arm)


def unit(
    cohort: Cohort, arm: str, outer: dict, task_subset: tuple[int, ...] | None = None
) -> pd.DataFrame:
    """One outer split of one arm: representation and hyperparameters chosen in training.

    ``task_subset`` restricts the analysis to a declared subset of task slots, which is how
    the paper's literature-fixed PaHaW subset (T2-T4) is reported beside the full task set.
    Metadata rows and every feature matrix are filtered together, so their alignment holds.
    """

    with threadpool_limits(1):
        metadata = load_metadata(cohort)
        features, models = arm_inputs(cohort, arm)
        if task_subset is not None:
            keep = metadata.task_id.isin(task_subset).to_numpy()
            metadata = metadata[keep].reset_index(drop=True)
            features = {name: matrix[keep] for name, matrix in features.items()}
        truth = (metadata.label.to_numpy() == cohort.positive_label).astype(np.int8)
        tasks = sorted(metadata.task_id.unique().tolist())
        train_ids = [str(value) for value in outer["train_subject_ids"]]
        test_ids = {str(value) for value in outer["test_subject_ids"]}

        seed = SELECTION_SEED + 1000 * int(outer["repeat"]) + int(outer["outer_fold"])
        folds = tuning_folds(metadata, train_ids, seed)

        scored: dict[str, dict] = {}
        for name, matrix in features.items():
            per_task = {}
            for task in tasks:
                best = (-1.0, 0)
                for index, model in enumerate(models):
                    values = []
                    for inner_train, inner_validation in folds:
                        a = rows_of(metadata, task, set(inner_train))
                        b = rows_of(metadata, task, set(inner_validation))
                        if len(np.unique(truth[a])) != 2 or not len(b):
                            continue
                        fitted = model.fit(matrix[a], truth[a])
                        values.append(macro_f1(truth[b], fitted.predict(matrix[b])))
                    score = float(np.mean(values)) if values else 0.0
                    if score > best[0]:
                        best = (score, index)
                per_task[task] = best
            scored[name] = {
                "tasks": per_task,
                "score": float(np.mean([value[0] for value in per_task.values()])),
            }
        chosen = max(features, key=lambda name: scored[name]["score"])

        matrix = features[chosen]
        records = []
        for task in tasks:
            train = rows_of(metadata, task, set(train_ids))
            test = rows_of(metadata, task, test_ids)
            if not len(test):
                continue
            model = models[scored[chosen]["tasks"][task][1]]
            fitted = model.fit(matrix[train], truth[train])
            predicted = fitted.predict(matrix[test]).astype(int)
            if hasattr(fitted, "decision_function"):
                scores = fitted.decision_function(matrix[test]).astype(float)
            else:
                scores = fitted.predict_proba(matrix[test])[:, 1].astype(float)
            for row, prediction, score in zip(test, predicted, scores, strict=True):
                records.append(
                    {
                        "repeat": int(outer["repeat"]),
                        "outer_fold": int(outer["outer_fold"]),
                        "task_id": int(task),
                        "subject_id": metadata.subject_id.iloc[row],
                        "y_true": int(truth[row]),
                        "y_pred": int(prediction),
                        "y_score": float(score),
                        "arm": arm,
                        "selected_representation": chosen,
                    }
                )
    return pd.DataFrame(records)


def run(
    cohort: Cohort,
    splits_name: str,
    step: str,
    arms: tuple[str, ...],
    task_subset: tuple[int, ...] | None = None,
) -> None:
    started = time.perf_counter()
    out = cohort.out_dir(step)
    splits = load_json(cohort.out_dir("splits") / f"{splits_name}.json")
    jobs = [(arm, outer) for arm in arms for outer in splits["outer_splits"]]
    print(f"\n=== {cohort.name}: {step} on {splits_name} splits, {len(jobs)} units")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        frames = Parallel(n_jobs=N_JOBS, verbose=1)(
            delayed(unit)(cohort, arm, outer, task_subset) for arm, outer in jobs
        )
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(out / "task_predictions.csv.gz", index=False)
    fused = majority_fusion(predictions, ["arm"])
    fused.to_csv(out / "participant_predictions.csv", index=False)

    participants, labels, cells = prepare(predictions)
    _, _, fused_cells = prepare(fused)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])

    rows = []
    for arm in arms:
        task_frame = predictions[predictions.arm == arm]
        part_frame = fused[fused.arm == arm]
        t_mean, t_low, t_high = bootstrap_ci(task_frame, weights, participants, cells)
        p_mean, p_low, p_high = bootstrap_ci(part_frame, weights, participants, fused_cells)
        chosen = task_frame.drop_duplicates(["repeat", "outer_fold"]).selected_representation
        rows.append(
            {
                "arm": arm,
                "recording_macro_f1": t_mean,
                "recording_ci_low": t_low,
                "recording_ci_high": t_high,
                "participant_macro_f1": p_mean,
                "participant_ci_low": p_low,
                "participant_ci_high": p_high,
                "selected_counts": chosen.value_counts().to_dict(),
                **{f"participant_{k}": v for k, v in descriptive(part_frame, "score").items()},
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    contrasts = []
    for index, left in enumerate(arms):
        for right in arms[index + 1 :]:
            for endpoint, frame, grid in (
                ("recording", predictions, cells),
                ("participant", fused, fused_cells),
            ):
                contrasts.append(
                    {
                        "family": f"{step}-{endpoint}",
                        "endpoint": endpoint,
                        "contrast": f"{left} - {right}",
                        **paired_test(
                            frame[frame.arm == left],
                            frame[frame.arm == right],
                            participants,
                            grid,
                            BOOTSTRAP["resamples"],
                            RANDOMIZATION_SEED,
                            weights,
                        ),
                    }
                )
    contrasts = pd.DataFrame(contrasts)
    contrasts["p_holm"] = pd.concat(
        [
            pd.Series(holm(group.p_value.tolist()), index=group.index)
            for _, group in contrasts.groupby("family")
        ]
    )
    contrasts.to_csv(out / "contrasts.csv", index=False)
    save_json(
        {
            "splits": splits_name,
            "arms": list(arms),
            "task_subset": list(task_subset) if task_subset else "all",
            "seconds": round(time.perf_counter() - started, 1),
        },
        out / "manifest.json",
    )
    print(summary.drop(columns=["selected_counts"]).round(4).to_string(index=False))
    for row in rows:
        print(f"  {row['arm']}: chosen {row['selected_counts']}")
    print()
    print(contrasts.round(4).to_string(index=False))


def main() -> None:
    for cohort in resolve_cohorts(sys.argv[1:]):
        if not cohort.clinical:
            print(f"skipping {cohort.name}: not a participant-level cohort")
            continue
        run(cohort, "screening", "e3_competitive", ARMS)


if __name__ == "__main__":
    main()
