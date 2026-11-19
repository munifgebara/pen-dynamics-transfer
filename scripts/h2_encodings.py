"""Step 2 — Experiment 1: one independent nested SVM per encoding, geometry and task.

Answers the first question of the paper's design on each new cohort: under a fixed descriptor
and classifier, do the encodings differ at all, and does any of them beat the bare static
trace? Nothing is selected here — every variant is evaluated on the same screening splits and
reported, which is exactly why the estimate of "the best one" in this table is optimistic and
why step 3 repeats the choice inside the training participants.

    .venv/Scripts/python scripts/h2_encodings.py [cohort ...]
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BOOTSTRAP, N_JOBS, RANDOMIZATION_SEED, SVM_SEARCH, VALIDATION, Cohort, load_features,
    load_json, load_metadata, resolve_cohorts, save_json,
)
from stats import (  # noqa: E402
    bootstrap_ci, descriptive, holm, majority_fusion, paired_test, prepare, stratified_weights,
)

from pdhms_restart.evaluation import candidates_from_config, run_nested_cv  # noqa: E402


GEOMETRIES = ("V0", "V3")


def variants(cohort: Cohort) -> list[str]:
    return [f"{geometry}_{encoding}" for geometry in GEOMETRIES for encoding in cohort.encodings]


def unit(cohort: Cohort, variant: str, outer: dict) -> pd.DataFrame:
    """One outer split of one variant, tuned only on its inner folds."""

    with threadpool_limits(1):
        metadata = load_metadata(cohort)
        features = load_features(cohort, f"{variant}_lpq_rgb")
        payload = {
            "outer_splits": [outer],
            "repeats": VALIDATION["repeats"],
            "outer_folds": VALIDATION["outer_folds"],
        }
        predictions, _, _ = run_nested_cv(
            metadata,
            features,
            payload,
            candidates_from_config(SVM_SEARCH),
            positive_label=cohort.positive_label,
        )
    predictions["variant"] = variant
    predictions["geometry"], predictions["encoding"] = variant.split("_", 1)
    predictions["y_score"] = predictions.pop("decision_score_pd")
    return predictions


def main() -> None:
    for cohort in resolve_cohorts(sys.argv[1:]):
        if not cohort.clinical:
            print(f"skipping {cohort.name}: not a participant-level cohort")
            continue
        started = time.perf_counter()
        out = cohort.out_dir("e1_encodings")
        splits = load_json(cohort.out_dir("splits") / "screening.json")
        jobs = [(variant, outer) for variant in variants(cohort) for outer in splits["outer_splits"]]
        print(f"\n=== {cohort.name}: E1 over {len(variants(cohort))} variants, {len(jobs)} units")

        with parallel_config(backend="loky", inner_max_num_threads=1):
            frames = Parallel(n_jobs=N_JOBS, verbose=1)(
                delayed(unit)(cohort, variant, outer) for variant, outer in jobs
            )
        predictions = pd.concat(frames, ignore_index=True)
        predictions.to_csv(out / "task_predictions.csv.gz", index=False)
        fused = majority_fusion(predictions, ["variant"])
        for frame in (fused,):
            frame["geometry"] = frame["variant"].str.split("_").str[0]
            frame["encoding"] = frame["variant"].str.split("_", n=1).str[1]
        fused.to_csv(out / "participant_predictions.csv", index=False)

        participants, labels, cells = prepare(predictions)
        _, _, fused_cells = prepare(fused)
        weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])

        rows = []
        for variant in variants(cohort):
            geometry, encoding = variant.split("_", 1)
            task_frame = predictions[predictions.variant == variant]
            part_frame = fused[fused.variant == variant]
            t_mean, t_low, t_high = bootstrap_ci(task_frame, weights, participants, cells)
            p_mean, p_low, p_high = bootstrap_ci(part_frame, weights, participants, fused_cells)
            rows.append(
                {
                    "geometry": geometry,
                    "encoding": cohort.short(encoding),
                    "variant": variant,
                    "recording_macro_f1": t_mean,
                    "recording_ci_low": t_low,
                    "recording_ci_high": t_high,
                    "participant_macro_f1": p_mean,
                    "participant_ci_low": p_low,
                    "participant_ci_high": p_high,
                    **{f"participant_{k}": v for k, v in descriptive(part_frame, "score").items()},
                }
            )
        summary = pd.DataFrame(rows)
        summary.to_csv(out / "summary.csv", index=False)

        per_task = (
            predictions.groupby(["variant", "task_id", "repeat"])
            .apply(
                lambda frame: descriptive(frame.assign(repeat=0), "y_score")["macro_f1"],
                include_groups=False,
            )
            .groupby(["variant", "task_id"])
            .mean()
            .unstack("variant")
        )
        per_task.to_csv(out / "per_task_macro_f1.csv")

        contrasts = []
        for geometry in GEOMETRIES:
            reference = f"{geometry}_static"
            for encoding in cohort.encodings:
                if encoding == "static":
                    continue
                variant = f"{geometry}_{encoding}"
                for endpoint, frame, grid in (
                    ("recording", predictions, cells),
                    ("participant", fused, fused_cells),
                ):
                    result = paired_test(
                        frame[frame.variant == variant],
                        frame[frame.variant == reference],
                        participants,
                        grid,
                        BOOTSTRAP["resamples"],
                        RANDOMIZATION_SEED,
                        weights,
                    )
                    contrasts.append(
                        {
                            "family": f"{geometry}-vs-static-{endpoint}",
                            "endpoint": endpoint,
                            "geometry": geometry,
                            "contrast": f"{cohort.short(encoding)} - static",
                            **result,
                        }
                    )
        # Declared geometry family: every V3 variant against its own V0 counterpart.
        for encoding in cohort.encodings:
            for endpoint, frame, grid in (
                ("recording", predictions, cells),
                ("participant", fused, fused_cells),
            ):
                result = paired_test(
                    frame[frame.variant == f"V3_{encoding}"],
                    frame[frame.variant == f"V0_{encoding}"],
                    participants,
                    grid,
                    BOOTSTRAP["resamples"],
                    RANDOMIZATION_SEED,
                    weights,
                )
                contrasts.append(
                    {
                        "family": f"V3-vs-V0-{endpoint}",
                        "endpoint": endpoint,
                        "geometry": "V3-V0",
                        "contrast": f"V3 - V0 ({cohort.short(encoding)})",
                        **result,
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
            {"units": len(jobs), "seconds": round(time.perf_counter() - started, 1)},
            out / "manifest.json",
        )
        print(summary.round(4).to_string(index=False))
        print()
        print(per_task.round(3).to_string())
        print()
        print(contrasts.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
