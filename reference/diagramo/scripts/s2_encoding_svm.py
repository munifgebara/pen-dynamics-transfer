"""E1: independent nested SVM for each of the nine encodings on all 14 tasks."""

from __future__ import annotations

import time

from joblib import Parallel, delayed, parallel_config
import pandas as pd
from threadpoolctl import threadpool_limits

from common import (ENCODING_ORDER, N_JOBS, RUNS, SHORT, SVM_SEARCH, load_json, load_lpq, load_metadata,
                    save_json)
from pdhms_restart.evaluation import candidates_from_config, run_nested_cv
from stats import (bootstrap_ci, descriptive, majority_fusion, paired_test, prepare, stratified_weights)

OUT = RUNS / "e1_encodings"


def unit(encoding: str, outer: dict) -> pd.DataFrame:
    with threadpool_limits(1):
        metadata = load_metadata()
        features = load_lpq(encoding)
        payload = {"outer_splits": [outer], "repeats": 5, "outer_folds": 5}
        predictions, selections, _ = run_nested_cv(metadata, features, payload, candidates_from_config(SVM_SEARCH))
    predictions["encoding"] = encoding
    predictions["y_score"] = predictions.pop("decision_score_pd")
    return predictions


def main() -> None:
    started = time.perf_counter()
    splits = load_json(RUNS / "cv_splits.json")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(encoding, outer) for encoding in ENCODING_ORDER for outer in splits["outer_splits"]]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        frames = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(unit)(e, o) for e, o in jobs)
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(OUT / "task_predictions.csv.gz", index=False)
    fused = majority_fusion(predictions, ["encoding"])
    fused.to_csv(OUT / "participant_predictions.csv", index=False)

    participants, labels, cells = prepare(predictions)
    _, _, fused_cells = prepare(fused)
    weights = stratified_weights(labels, 10_000, 20260915)
    rows = []
    for encoding in ENCODING_ORDER:
        task = predictions[predictions.encoding == encoding]
        part = fused[fused.encoding == encoding]
        t_mean, t_low, t_high = bootstrap_ci(task, weights, participants, cells)
        p_mean, p_low, p_high = bootstrap_ci(part, weights, participants, fused_cells)
        rows.append({"encoding": SHORT[encoding], "task_mean_macro_f1": t_mean, "task_ci_low": t_low, "task_ci_high": t_high,
                     "participant_macro_f1": p_mean, "participant_ci_low": p_low, "participant_ci_high": p_high,
                     **{f"participant_{k}": v for k, v in descriptive(part, "score").items()}})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    per_task = (predictions.groupby(["encoding", "task_id", "repeat"])
                .apply(lambda f: descriptive(f.assign(repeat=0), "y_score")["macro_f1"], include_groups=False)
                .groupby(["encoding", "task_id"]).mean().unstack("encoding"))
    per_task = per_task[ENCODING_ORDER].rename(columns=SHORT)
    per_task.to_csv(OUT / "per_task_macro_f1.csv")

    contrasts = []
    static_task = predictions[predictions.encoding == "static"]
    static_part = fused[fused.encoding == "static"]
    for encoding in ENCODING_ORDER[1:]:
        for endpoint, frame, reference, grid in (("task_mean", predictions, static_task, cells),
                                                 ("participant", fused, static_part, fused_cells)):
            result = paired_test(frame[frame.encoding == encoding], reference, participants, grid,
                                 10_000, 20260916, weights)
            contrasts.append({"endpoint": endpoint, "contrast": f"{SHORT[encoding]} - static", **result})
    contrasts = pd.DataFrame(contrasts)
    from stats import holm
    contrasts["p_holm"] = pd.concat([pd.Series(holm(g.p_value.tolist()), index=g.index)
                                     for _, g in contrasts.groupby("endpoint")])
    contrasts.to_csv(OUT / "contrasts_vs_static.csv", index=False)
    save_json({"seconds": time.perf_counter() - started, "units": len(jobs)}, OUT / "manifest.json")
    print(summary.round(4).to_string(index=False))
    print(per_task.round(3).to_string())
    print(contrasts.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
