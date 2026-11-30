"""Addendum A — is the ParkinsonHW result acquisition rather than disease?

E1 put the two strongest contrasts of that cohort in the GripAngle channel. The 61 PD
participants come from two directories, `hw_dataset/parkinson` and `new_dataset/parkinson`,
while all 15 controls come from `hw_dataset/control`. If those directories are two
acquisition setups, a channel that drifts between setups can reach the label without passing
through the disease. Two checks, both declared in `protocols/PROTOCOL-parkinsonhw.md` before
either was computed:

* **A1** — predict the *source directory* among PD participants only (37 `new_dataset` vs 24
  `hw_dataset`), with the same representations and the same nested design. A representation
  that predicts the source well is carrying acquisition information.
* **A2** — repeat the four competitive arms inside `hw_dataset` alone, where every
  participant came from one directory.

    .venv/Scripts/python scripts/a1_parkinsonhw_source.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BOOTSTRAP, COHORTS, ENCODING_SIGNALS, N_JOBS, RANDOMIZATION_SEED, SELECTION_SEED,
    SVM_SEARCH, VALIDATION, load_features, load_metadata, save_json,
)
from h3_selection_controls import macro_f1, rows_of, tuning_folds  # noqa: E402
from h5_competitive import logistic_models  # noqa: E402
from stats import (  # noqa: E402
    bootstrap_ci, descriptive, holm, majority_fusion, paired_test, prepare, stratified_weights,
)

from pdhms_restart.evaluation import build_splits, candidates_from_config, make_model  # noqa: E402


COHORT = COHORTS["parkinsonhw"]
SOURCE_POSITIVE = "new_dataset"
SOURCE_NEGATIVE = "hw_dataset"


def annotated_metadata() -> pd.DataFrame:
    """Metadata with the acquisition directory attached to every recording."""

    metadata = load_metadata(COHORT)
    metadata["source_dir"] = np.where(
        metadata.source_path.str.startswith("new_dataset"), SOURCE_POSITIVE, SOURCE_NEGATIVE
    )
    return metadata


def relabel(frame: pd.DataFrame, label_column: str) -> pd.DataFrame:
    """Frame whose single ``label`` column is the one this analysis classifies."""

    if label_column == "label":
        return frame
    return frame.drop(columns=["label"]).rename(columns={label_column: "label"})


def arm_inputs(arm: str, rows: np.ndarray) -> tuple[dict[str, np.ndarray], list]:
    svm_models = [make_model(candidate) for candidate in candidates_from_config(SVM_SEARCH)]
    dynamic = [name for name in COHORT.encodings if ENCODING_SIGNALS[name]]
    if arm == "lpq_static":
        return {"static": load_features(COHORT, "V0_static_lpq_rgb")[rows]}, svm_models
    if arm == "lpq_selected":
        return (
            {name: load_features(COHORT, f"V0_{name}_lpq_rgb")[rows] for name in dynamic},
            svm_models,
        )
    if arm == "kinematic83":
        return {"kinematic": load_features(COHORT, "kinematic")[rows]}, svm_models
    if arm == "resnet18_selected":
        return (
            {name: load_features(COHORT, f"V0_{name}_resnet18")[rows] for name in dynamic},
            logistic_models(),
        )
    if arm == "resnet18_static":
        # Addendum F: the bare trace under the backbone, which is the baseline the backbone's
        # own minimap arm has to beat. `lpq_static` is a different descriptor and a different grid.
        return {"static": load_features(COHORT, "V0_static_resnet18")[rows]}, logistic_models()
    if arm in ("dinov2_selected", "dinov2_mean_selected"):
        # Addendum J, on the clean sub-cohort: same minimaps, same selection, DINOv2 descriptor.
        suffix = "dinov2_mean" if arm.endswith("mean_selected") else "dinov2"
        return (
            {name: load_features(COHORT, f"V0_{name}_{suffix}")[rows] for name in dynamic},
            logistic_models(),
        )
    if arm in ("dinov2_static", "dinov2_mean_static"):
        suffix = "dinov2_mean" if arm.endswith("mean_static") else "dinov2"
        return {"static": load_features(COHORT, f"V0_static_{suffix}")[rows]}, logistic_models()
    if arm in ("lpq_open", "dinov2_open"):
        # Correction J-2, on the clean sub-cohort: static enters as one more candidate.
        descriptor = "lpq_rgb" if arm == "lpq_open" else "dinov2"
        models = svm_models if arm == "lpq_open" else logistic_models()
        candidates = {"static": load_features(COHORT, f"V0_static_{descriptor}")[rows]}
        candidates.update(
            {name: load_features(COHORT, f"V0_{name}_{descriptor}")[rows] for name in dynamic}
        )
        return candidates, models
    if arm == "capture_artifact":
        # Addendum C1: sampling period and clock origin only - neither can be a symptom.
        return {
            "capture_artifact": load_features(COHORT, "acquisition_nuisance")[rows][:, [0, 3]]
        }, svm_models
    if arm == "acquisition_nuisance":
        # Addendum B1: six per-recording capture descriptors, no handwriting at all.
        return {"acquisition_nuisance": load_features(COHORT, "acquisition_nuisance")[rows]}, svm_models
    if arm.startswith("lpq:"):
        return {arm: load_features(COHORT, f"V0_{arm[4:]}_lpq_rgb")[rows]}, svm_models
    raise ValueError(arm)


def unit(
    metadata: pd.DataFrame,
    rows: np.ndarray,
    label_column: str,
    positive: str,
    arm: str,
    outer: dict,
) -> pd.DataFrame:
    """One outer split of one arm on an arbitrary sub-cohort and label column."""

    with threadpool_limits(1):
        frame = metadata.iloc[rows].reset_index(drop=True)
        truth = (frame[label_column].to_numpy() == positive).astype(np.int8)
        tasks = sorted(frame.task_id.unique().tolist())
        train_ids = [str(value) for value in outer["train_subject_ids"]]
        test_ids = {str(value) for value in outer["test_subject_ids"]}
        features, models = arm_inputs(arm, rows)

        seed = SELECTION_SEED + 1000 * int(outer["repeat"]) + int(outer["outer_fold"])
        folds = tuning_folds(relabel(frame, label_column), train_ids, seed)

        scored: dict[str, dict] = {}
        for name, matrix in features.items():
            per_task = {}
            for task in tasks:
                best = (-1.0, 0)
                for index, model in enumerate(models):
                    values = []
                    for inner_train, inner_validation in folds:
                        a = rows_of(frame, task, set(inner_train))
                        b = rows_of(frame, task, set(inner_validation))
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
            train = rows_of(frame, task, set(train_ids))
            test = rows_of(frame, task, test_ids)
            if not len(test) or len(np.unique(truth[train])) != 2:
                continue
            fitted = models[scored[chosen]["tasks"][task][1]].fit(matrix[train], truth[train])
            predicted = fitted.predict(matrix[test]).astype(int)
            scores = (
                fitted.decision_function(matrix[test])
                if hasattr(fitted, "decision_function")
                else fitted.predict_proba(matrix[test])[:, 1]
            ).astype(float)
            for row, prediction, score in zip(test, predicted, scores, strict=True):
                records.append(
                    {
                        "repeat": int(outer["repeat"]),
                        "outer_fold": int(outer["outer_fold"]),
                        "task_id": int(task),
                        "subject_id": frame.subject_id.iloc[row],
                        "y_true": int(truth[row]),
                        "y_pred": int(prediction),
                        "y_score": float(score),
                        "arm": arm,
                        "selected_representation": chosen,
                    }
                )
    return pd.DataFrame(records)


def evaluate(
    metadata: pd.DataFrame,
    rows: np.ndarray,
    label_column: str,
    positive: str,
    arms: list[str],
    out: Path,
    title: str,
    design: dict | None = None,
) -> pd.DataFrame:
    """Run every arm on one sub-cohort and write its summary and contrasts."""

    design = design or VALIDATION
    frame = relabel(metadata.iloc[rows].reset_index(drop=True), label_column)
    splits = build_splits(
        frame,
        repeats=design["repeats"],
        outer_folds=design["outer_folds"],
        inner_folds=design["inner_folds"],
        master_seed=design["master_seed"],
    )
    participant_counts = frame.drop_duplicates("subject_id").label.value_counts().to_dict()
    print(f"\n--- {title}: {len(frame)} recordings, {frame.subject_id.nunique()} participants, {participant_counts}")
    jobs = [(arm, outer) for arm in arms for outer in splits["outer_splits"]]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        frames = Parallel(n_jobs=N_JOBS, verbose=1)(
            delayed(unit)(metadata, rows, label_column, positive, arm, outer)
            for arm, outer in jobs
        )
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(out / "task_predictions.csv.gz", index=False)
    fused = majority_fusion(predictions, ["arm"])

    participants, labels, cells = prepare(predictions)
    _, _, fused_cells = prepare(fused)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])
    rows_out = []
    for arm in arms:
        part_frame = fused[fused.arm == arm]
        task_frame = predictions[predictions.arm == arm]
        t_mean, t_low, t_high = bootstrap_ci(task_frame, weights, participants, cells)
        p_mean, p_low, p_high = bootstrap_ci(part_frame, weights, participants, fused_cells)
        rows_out.append(
            {
                "arm": arm,
                "recording_macro_f1": t_mean,
                "recording_ci_low": t_low,
                "recording_ci_high": t_high,
                "participant_macro_f1": p_mean,
                "participant_ci_low": p_low,
                "participant_ci_high": p_high,
                **{f"participant_{k}": v for k, v in descriptive(part_frame, "score").items()},
            }
        )
    summary = pd.DataFrame(rows_out)
    summary.to_csv(out / "summary.csv", index=False)

    contrasts = []
    for index, left in enumerate(arms):
        for right in arms[index + 1 :]:
            for endpoint, source, grid in (
                ("recording", predictions, cells),
                ("participant", fused, fused_cells),
            ):
                contrasts.append(
                    {
                        "endpoint": endpoint,
                        "contrast": f"{left} - {right}",
                        **paired_test(
                            source[source.arm == left],
                            source[source.arm == right],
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
            for _, group in contrasts.groupby("endpoint")
        ]
    )
    contrasts.to_csv(out / "contrasts.csv", index=False)

    save_json(
        {"title": title, "participants": participant_counts, "recordings": int(len(frame))},
        out / "cohort.json",
    )
    print(summary.round(4).to_string(index=False))
    print()
    print(contrasts[contrasts.endpoint == "participant"].round(4).to_string(index=False))
    return summary


def main() -> None:
    started = time.perf_counter()
    metadata = annotated_metadata()
    dynamic = [name for name in COHORT.encodings if ENCODING_SIGNALS[name]]

    # A1 — predict the acquisition directory among PD participants only.
    pd_rows = np.flatnonzero(metadata.label.to_numpy() == COHORT.positive_label)
    a1_arms = ["lpq_static"] + [f"lpq:{name}" for name in dynamic] + ["kinematic83"]
    a1 = evaluate(
        metadata,
        pd_rows,
        "source_dir",
        SOURCE_POSITIVE,
        a1_arms,
        COHORT.out_dir("a1_source_among_pd"),
        "A1 new_dataset vs hw_dataset, PD participants only",
    )

    # A2 — the four competitive arms inside hw_dataset alone.
    hw_rows = np.flatnonzero(metadata.source_dir.to_numpy() == SOURCE_NEGATIVE)
    a2 = evaluate(
        metadata,
        hw_rows,
        "label",
        COHORT.positive_label,
        ["lpq_static", "lpq_selected", "kinematic83", "resnet18_selected"],
        COHORT.out_dir("a2_within_hw_dataset"),
        "A2 PD vs H inside hw_dataset only",
    )

    save_json(
        {
            "a1_max_participant_macro_f1": float(a1.participant_macro_f1.max()),
            "a1_best_arm": a1.loc[a1.participant_macro_f1.idxmax(), "arm"],
            "a2_participant_macro_f1": dict(zip(a2.arm, a2.participant_macro_f1.round(4))),
            "seconds": round(time.perf_counter() - started, 1),
        },
        COHORT.out_dir("a1_source_among_pd") / "addendum_a_manifest.json",
    )


if __name__ == "__main__":
    main()
