"""Step 3 — Experiment 2: training-only encoding selection and the spatial controls.

Two questions, both of which E1 cannot answer.

**Can the encoding be chosen?** E1 reports every encoding on the same test folds, so its best
row is an optimistic estimate of a choice made in hindsight. Here the encoding is picked
**inside each outer training set** by mean inner macro F1 over three participant-stratified
tuning folds, then refitted on all training participants and used once on the outer test. If
the honest figure falls back to the static level, the finding is that the minimap exists but
cannot be selected — which is a result, not a failure to report.

**Does the gain come from where the signal sits on the trace?** The spatial controls move the
signal values along the stroke while keeping the geometry, the contact mask and the
per-recording normalisation identical: a circular shift within each stroke, and a joint
permutation within each stroke. If the controlled images score as well as the authentic ones,
the classifier is reading the signal's *distribution*, not its *position* — the hypothesis the
paper's localisation argument rests on. On PaHaW the controls hurt; on DiaGraMo they did not.

    .venv/Scripts/python scripts/h3_selection_controls.py [cohort ...]
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BOOTSTRAP, CONTROL_SEEDS, ENCODING_SIGNALS, N_JOBS, RANDOMIZATION_SEED, SELECTION_SEED,
    SVM_SEARCH, Cohort, load_features, load_json, load_metadata, resolve_cohorts, save_json,
)
from stats import (  # noqa: E402
    bootstrap_ci, descriptive, holm, majority_fusion, paired_test, prepare, stratified_weights,
)

from pdhms_restart.dynamic_image import DynamicRenderConfig  # noqa: E402
from pdhms_restart.evaluation import candidates_from_config, make_model  # noqa: E402
from pdhms_restart.lpq import extract  # noqa: E402
from pdhms_restart.spatial_controls import render_spatial_control_array  # noqa: E402


CONDITIONS = ("authentic", "circular_shift", "joint_permutation")
TUNING_FOLDS = 3


# --- control rendering -------------------------------------------------------------------


def control_features(cohort: Cohort, control: str) -> None:
    """Render and describe every dynamic encoding under one spatial control (geometry V0)."""

    samples = cohort.reader.index_samples(cohort.root, list(cohort.tasks))
    dynamic = [name for name in cohort.encodings if ENCODING_SIGNALS[name]]
    target = cohort.features_dir() / f"{control}_{dynamic[-1]}_lpq_rgb.npz"
    if target.exists():
        print(f"  {control}: already present, skipped")
        return

    def one(sample) -> dict[str, np.ndarray]:
        points = cohort.load(sample)
        record_key = sample.path.relative_to(cohort.root).as_posix() + f"#t{sample.task_id}"
        out: dict[str, np.ndarray] = {}
        for encoding in dynamic:
            raster, _ = render_spatial_control_array(
                points,
                ENCODING_SIGNALS[encoding],
                DynamicRenderConfig(),
                control=control,
                record_key=record_key,
                seed=CONTROL_SEEDS[control],
            )
            out[encoding] = extract(raster)
        return out

    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=N_JOBS, batch_size=2, verbose=1)(
            delayed(one)(sample) for sample in samples
        )
    for encoding in dynamic:
        matrix = np.vstack([item[encoding] for item in results]).astype(np.float32)
        np.savez_compressed(
            cohort.features_dir() / f"{control}_{encoding}_lpq_rgb.npz", features=matrix
        )
    print(f"  {control}: {len(samples)} recordings x {len(dynamic)} encodings")


# --- training-only selection --------------------------------------------------------------


def tuning_folds(metadata: pd.DataFrame, train_ids: list[str], seed: int) -> list[tuple[list, list]]:
    """Three participant-stratified folds over the outer training participants only."""

    subjects = (
        metadata[metadata.subject_id.isin(train_ids)][["subject_id", "label"]]
        .drop_duplicates()
        .sort_values("subject_id")
        .reset_index(drop=True)
    )
    splitter = StratifiedKFold(TUNING_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for train, validation in splitter.split(subjects.subject_id, subjects.label):
        folds.append(
            (
                subjects.iloc[train].subject_id.tolist(),
                subjects.iloc[validation].subject_id.tolist(),
            )
        )
    return folds


def macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    tn = np.count_nonzero((truth == 0) & (predicted == 0))
    tp = np.count_nonzero((truth == 1) & (predicted == 1))
    wrong = np.count_nonzero(truth != predicted)
    negative = 2 * tn / (2 * tn + wrong) if 2 * tn + wrong else 0.0
    positive = 2 * tp / (2 * tp + wrong) if 2 * tp + wrong else 0.0
    return float((negative + positive) / 2)


def rows_of(metadata: pd.DataFrame, task: int, ids: set[str]) -> np.ndarray:
    return np.flatnonzero(
        (metadata.task_id.to_numpy() == task) & metadata.subject_id.isin(ids).to_numpy()
    )


def unit(
    cohort: Cohort,
    condition: str,
    policy: str,
    outer: dict,
    task_subset: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """One outer split: choose an encoding inside training, then predict the test once."""

    with threadpool_limits(1):
        metadata = load_metadata(cohort)
        truth = (metadata.label.to_numpy() == cohort.positive_label).astype(np.int8)
        tasks = sorted(metadata.task_id.unique().tolist())
        if task_subset is not None:
            keep = set(int(value) for value in task_subset)
            tasks = [task for task in tasks if int(task) in keep]
        candidates = candidates_from_config(SVM_SEARCH)
        train_ids = [str(value) for value in outer["train_subject_ids"]]
        test_ids = {str(value) for value in outer["test_subject_ids"]}

        dynamic = [name for name in cohort.encodings if ENCODING_SIGNALS[name]]
        if policy == "static":
            eligible, prefix = ["static"], "V0"
        else:
            eligible, prefix = dynamic, "V0" if condition == "authentic" else condition
        features = {
            name: load_features(
                cohort, f"{'V0' if name == 'static' else prefix}_{name}_lpq_rgb"
            )
            for name in eligible
        }

        seed = SELECTION_SEED + 1000 * int(outer["repeat"]) + int(outer["outer_fold"])
        folds = tuning_folds(metadata, train_ids, seed)

        scored: dict[str, dict] = {}
        for name, matrix in features.items():
            per_task = {}
            for task in tasks:
                best = (-1.0, 0)
                for index, candidate in enumerate(candidates):
                    values = []
                    for inner_train, inner_validation in folds:
                        a = rows_of(metadata, task, set(inner_train))
                        b = rows_of(metadata, task, set(inner_validation))
                        if len(np.unique(truth[a])) != 2 or not len(b):
                            continue
                        model = make_model(candidate).fit(matrix[a], truth[a])
                        values.append(macro_f1(truth[b], model.predict(matrix[b])))
                    score = float(np.mean(values)) if values else 0.0
                    if score > best[0]:
                        best = (score, index)
                per_task[task] = best
            scored[name] = {
                "tasks": per_task,
                "score": float(np.mean([value[0] for value in per_task.values()])),
            }
        chosen = max(eligible, key=lambda name: scored[name]["score"])

        matrix = features[chosen]
        records = []
        for task in tasks:
            train = rows_of(metadata, task, set(train_ids))
            test = rows_of(metadata, task, test_ids)
            if not len(test):
                continue
            candidate = candidates[scored[chosen]["tasks"][task][1]]
            model = make_model(candidate).fit(matrix[train], truth[train])
            predicted = model.predict(matrix[test]).astype(int)
            scores = model.decision_function(matrix[test]).astype(float)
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
                        "condition": condition,
                        "policy": policy,
                        "arm": f"{policy}:{condition}",
                        "selected_encoding": chosen,
                        "inner_macro_f1": scored[chosen]["score"],
                    }
                )
    return pd.DataFrame(records)


def run(
    cohort: Cohort,
    step: str = "e2_selection",
    task_subset: tuple[int, ...] | None = None,
    splits: dict | None = None,
) -> None:
    """E2 on one cohort, optionally restricted to a subset of task slots.

    `splits` overrides the screening partition, which is what addendum O needs: the same four
    arms over a sub-cohort and a different design. Left None, the behaviour is unchanged.
    """

    started = time.perf_counter()
    out = cohort.out_dir(step)
    print(f"\n=== {cohort.name}: E2 rendering spatial controls")
    for control in ("circular_shift", "joint_permutation"):
        control_features(cohort, control)

    splits = splits or load_json(cohort.out_dir("splits") / "screening.json")
    dynamic = [name for name in cohort.encodings if ENCODING_SIGNALS[name]]
    arms = [("authentic", "static"), ("authentic", "selected")]
    if len(dynamic) > 1:
        arms = [("authentic", "static"), ("authentic", "selected")]
    arms += [(control, "selected") for control in ("circular_shift", "joint_permutation")]
    jobs = [
        (condition, policy, outer)
        for condition, policy in arms
        for outer in splits["outer_splits"]
    ]
    print(f"=== {cohort.name}: E2 over {len(arms)} arms, {len(jobs)} units")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        frames = Parallel(n_jobs=N_JOBS, verbose=1)(
            delayed(unit)(cohort, condition, policy, outer, task_subset)
            for condition, policy, outer in jobs
        )
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(out / "task_predictions.csv.gz", index=False)
    fused = majority_fusion(predictions, ["arm"])
    fused.to_csv(out / "participant_predictions.csv", index=False)

    participants, labels, cells = prepare(predictions)
    _, _, fused_cells = prepare(fused)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])

    rows = []
    for condition, policy in arms:
        arm = f"{policy}:{condition}"
        task_frame = predictions[predictions.arm == arm]
        part_frame = fused[fused.arm == arm]
        t_mean, t_low, t_high = bootstrap_ci(task_frame, weights, participants, cells)
        p_mean, p_low, p_high = bootstrap_ci(part_frame, weights, participants, fused_cells)
        counts = task_frame.drop_duplicates(["repeat", "outer_fold"]).selected_encoding
        rows.append(
            {
                "arm": arm,
                "policy": policy,
                "condition": condition,
                "recording_macro_f1": t_mean,
                "recording_ci_low": t_low,
                "recording_ci_high": t_high,
                "participant_macro_f1": p_mean,
                "participant_ci_low": p_low,
                "participant_ci_high": p_high,
                "selected_counts": counts.value_counts().to_dict(),
                **{f"participant_{k}": v for k, v in descriptive(part_frame, "score").items()},
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    contrasts = []
    reference = "static:authentic"
    for condition, policy in arms:
        arm = f"{policy}:{condition}"
        if arm == reference:
            continue
        for endpoint, frame, grid in (
            ("recording", predictions, cells),
            ("participant", fused, fused_cells),
        ):
            contrasts.append(
                {
                    "family": f"e2-{endpoint}",
                    "endpoint": endpoint,
                    "contrast": f"{arm} - {reference}",
                    **paired_test(
                        frame[frame.arm == arm],
                        frame[frame.arm == reference],
                        participants,
                        grid,
                        BOOTSTRAP["resamples"],
                        RANDOMIZATION_SEED,
                        weights,
                    ),
                }
            )
    for control in ("circular_shift", "joint_permutation"):
        for endpoint, frame, grid in (
            ("recording", predictions, cells),
            ("participant", fused, fused_cells),
        ):
            contrasts.append(
                {
                    "family": f"e2-{endpoint}",
                    "endpoint": endpoint,
                    "contrast": f"selected:authentic - selected:{control}",
                    **paired_test(
                        frame[frame.arm == "selected:authentic"],
                        frame[frame.arm == f"selected:{control}"],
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
        {"arms": [f"{p}:{c}" for c, p in arms], "seconds": round(time.perf_counter() - started, 1)},
        out / "manifest.json",
    )
    print(summary.drop(columns=["selected_counts"]).round(4).to_string(index=False))
    print()
    for row in rows:
        print(f"  {row['arm']}: chosen encodings {row['selected_counts']}")
    print()
    print(contrasts.round(4).to_string(index=False))


def main() -> None:
    for cohort in resolve_cohorts(sys.argv[1:]):
        if not cohort.clinical:
            print(f"skipping {cohort.name}: not a participant-level cohort")
            continue
        run(cohort)


if __name__ == "__main__":
    main()
