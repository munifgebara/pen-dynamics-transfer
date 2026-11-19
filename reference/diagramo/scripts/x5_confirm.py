"""Addendum B: re-run the screened winner and references on new participant splits."""

from __future__ import annotations

import json
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import N_JOBS, RUNS, load_metadata, save_json
from pdhms_restart.data import POSITIVE_LABEL
from pdhms_restart.evaluation import build_splits
from pdhms_restart.nested_selection import build_selection_plan
from x3_fusion_eval import early_config, load_features, per_task_config

OUT = RUNS / "x5_confirm"


def run_unit(metadata, families, outer, destination):
    path = Path(destination)
    if path.exists():
        return destination
    with threadpool_limits(1):
        truth = metadata.label.eq(POSITIVE_LABEL).to_numpy(dtype=np.int8)
        children = sorted(metadata.subject_id.unique())
        rows = []
        for variant in ("V0", "V3"):
            encoding, _, test, _ = per_task_config(metadata, truth, families[variant], outer)
            rows.extend({"arm": f"{variant} majority", "encoding": encoding, "subject_id": c, "y_pred": p, "y_score": s}
                        for c, p, s in test["majority"])
        for arm, family in (("V3 early fusion", "V3"), ("kinematic early fusion", "kinematic"),
                            ("V3+kinematic early fusion", "V3+kinematic")):
            encoding, _, test, _ = early_config(metadata, truth, families[family], outer, children)
            rows.extend({"arm": arm, "encoding": encoding, "subject_id": c, "y_pred": p, "y_score": s} for c, p, s in test)
    payload = {"repeat": outer["repeat"], "outer_fold": outer["outer_fold"], "predictions": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return destination


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata()[["subject_id", "task_id", "repetition_id", "label"]]
    plan_path = OUT / "selection_plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        splits = build_splits(metadata, repeats=5, outer_folds=5, inner_folds=3, master_seed=20261016)
        plan = build_selection_plan(metadata, splits, {"validation": {"master_seed": 20261017, "meta_folds": 3, "tuning_folds": 3}})
        save_json(plan, plan_path)
    families = load_features()
    families = {"V0": families["V0"], "V3": families["V3"], "kinematic": families["kinematic"],
                "V3+kinematic": {e: np.hstack([m, families["kinematic"]["kinematic"]]) for e, m in families["V3"].items()}}
    jobs = [(outer, OUT / "units" / f"r{outer['repeat']:02}_f{outer['outer_fold']:02}.json") for outer in plan["outer_splits"]]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for count, path in enumerate(Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
                delayed(run_unit)(metadata, families, outer, str(path)) for outer, path in jobs), 1):
            print(f"{count}/{len(jobs)} {Path(path).stem} {time.perf_counter() - started:.0f}s", flush=True)
    truth = metadata.drop_duplicates("subject_id").set_index("subject_id").label.eq(POSITIVE_LABEL).astype(int)
    rows = []
    for path in sorted((OUT / "units").glob("*.json")):
        unit = json.loads(path.read_text(encoding="utf-8"))
        rows.extend({"repeat": unit["repeat"], "outer_fold": unit["outer_fold"], "task_id": 0, **row,
                     "y_true": int(truth[row["subject_id"]])} for row in unit["predictions"])
    predictions = pd.DataFrame(rows)
    predictions.to_csv(OUT / "participant_predictions.csv", index=False)

    from stats import bootstrap_ci, descriptive, holm, paired_test, prepare, stratified_weights
    arms = ["V0 majority", "V3 majority", "V3 early fusion", "kinematic early fusion", "V3+kinematic early fusion"]
    participants, labels, _ = prepare(predictions[predictions.arm == arms[0]])
    cells = [(r, 0) for r in range(1, 6)]
    weights = stratified_weights(labels, 10_000, 20261018)
    absolute = []
    for arm in arms:
        current = predictions[predictions.arm == arm]
        value, low, high = bootstrap_ci(current, weights, participants, cells)
        absolute.append({"arm": arm, "macro_f1": value, "ci_low": low, "ci_high": high,
                         **{k: v for k, v in descriptive(current, "y_score").items() if k != "macro_f1"}})
    absolute = pd.DataFrame(absolute)
    reference = predictions[predictions.arm == arms[0]]
    contrasts = pd.DataFrame([{"contrast": f"{arm} - V0 majority",
                               **paired_test(predictions[predictions.arm == arm], reference, participants, cells,
                                             10_000, 20261019 + i, weights)} for i, arm in enumerate(arms[1:])])
    contrasts["p_holm"] = holm(contrasts.p_value.tolist())
    extra = pd.DataFrame([{"contrast": f"{a} - {b}", **paired_test(predictions[predictions.arm == a], predictions[predictions.arm == b],
                                                                   participants, cells, 10_000, 20261030 + i, weights)}
                          for i, (a, b) in enumerate([("V3 early fusion", "kinematic early fusion"),
                                                      ("V3+kinematic early fusion", "kinematic early fusion")])])
    absolute.to_csv(OUT / "absolute.csv", index=False)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    extra.to_csv(OUT / "descriptive_contrasts.csv", index=False)
    choices = predictions.drop_duplicates(["repeat", "outer_fold", "arm"]).groupby(["arm", "encoding"]).size()
    choices.rename("outer_units").reset_index().to_csv(OUT / "encoding_choices.csv", index=False)
    save_json({"seconds": time.perf_counter() - started}, OUT / "manifest.json")
    pd.set_option("display.width", 250)
    for table in (absolute, contrasts, extra, choices.reset_index()):
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
