"""Endpoints, intervals and declared contrasts for E2, E3 and E4 (E1 is analysed in s2)."""

from __future__ import annotations

import sys

import pandas as pd

from common import RUNS, SHORT, save_json
from stats import (bootstrap_ci, descriptive, holm, majority_fusion, paired_test, prepare, stratified_weights)

OUT = RUNS / "analysis"
RESAMPLES = 10_000


def normalise(frame: pd.DataFrame, score: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["subject_id"] = frame.subject_id.astype(str)
    frame["y_score"] = frame[score]
    return frame


def absolute(frame, weights, participants, cells, score="y_score"):
    value, low, high = bootstrap_ci(frame, weights, participants, cells)
    return {"macro_f1": value, "ci_low": low, "ci_high": high,
            **{k: v for k, v in descriptive(frame, score).items() if k != "macro_f1"}}


def family(pairs, participants, cells, weights, seed):
    rows = []
    for index, (name, a, b) in enumerate(pairs):
        rows.append({"contrast": name, **paired_test(a, b, participants, cells, RESAMPLES, seed + index, weights)})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p_value.tolist())
    return table


def expand_seeds(frame: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    """Treat control seeds as additional repeats; the reference is duplicated accordingly."""

    parts = []
    for index, seed in enumerate(seeds):
        part = frame[frame.control_seed == seed] if "control_seed" in frame and frame.control_seed.nunique() > 1 else frame
        parts.append(part.assign(repeat=part.repeat + 5 * index))
    return pd.concat(parts, ignore_index=True)


def e2(weights_seed: int) -> dict:
    base = RUNS / "e2_nested_selection"
    task = normalise(pd.read_csv(base / "task_predictions.csv.gz", dtype={"subject_id": str}), "decision_score_pd")
    fusion = normalise(pd.read_csv(base / "fusion_predictions.csv", dtype={"subject_id": str}), "decision_score_pd")
    selections = pd.read_csv(base / "selections.csv")
    participants, labels, cells = prepare(task)
    weights = stratified_weights(labels, RESAMPLES, weights_seed)
    policies = {p: task[task.policy == p] for p in ("static", "auth9", "auth8")}
    rows = [{"policy": p, "endpoint": "task_mean", **absolute(f, weights, participants, cells)} for p, f in policies.items()]
    _, _, fcells = prepare(fusion)
    for p in ("static", "auth9", "auth8"):
        rows.append({"policy": p, "endpoint": "participant_fusion",
                     **absolute(fusion[fusion.policy == p], weights, participants, fcells)})
    seeds = sorted(task[task.control_seed > 0].control_seed.unique().tolist())
    control_cells = sorted({(r + 5 * i, t) for i in range(len(seeds)) for r, t in cells})
    auth8_expanded = expand_seeds(policies["auth8"].drop(columns="control_seed"), seeds)
    pairs = [("auth9 - static", policies["auth9"], policies["static"]),
             ("auth8 - static", policies["auth8"], policies["static"])]
    global_rows = family(pairs, participants, cells, weights, 20260920)
    control_rows = []
    for method in ("circular_shift", "joint_permutation"):
        control = expand_seeds(task[task.policy == method], seeds)
        rows.append({"policy": method, "endpoint": "task_mean_3seeds",
                     **absolute(control, weights, participants, control_cells)})
        control_rows.append((f"auth8 - {method}", auth8_expanded, control))
    control_table = family(control_rows, participants, control_cells, weights, 20260930)
    contrasts = pd.concat([global_rows, control_table], ignore_index=True)
    contrasts["p_holm_family4"] = holm(contrasts.p_value.tolist())
    fusion_pairs = family([("auth9 - static", fusion[fusion.policy == "auth9"], fusion[fusion.policy == "static"]),
                           ("auth8 - static", fusion[fusion.policy == "auth8"], fusion[fusion.policy == "static"])],
                          participants, fcells, weights, 20260940)
    outer = selections[(selections.phase == "outer_train") & (selections.condition == "authentic")]
    chosen = outer.groupby(["policy", "encoding"]).size().rename("outer_units").reset_index()
    chosen["encoding"] = chosen.encoding.map(SHORT)
    rules = outer.groupby(["policy", "fusion_rule"]).size().rename("outer_units").reset_index()
    pd.DataFrame(rows).to_csv(OUT / "e2_absolute.csv", index=False)
    contrasts.to_csv(OUT / "e2_task_contrasts.csv", index=False)
    fusion_pairs.to_csv(OUT / "e2_fusion_contrasts.csv", index=False)
    chosen.to_csv(OUT / "e2_selected_encodings.csv", index=False)
    rules.to_csv(OUT / "e2_selected_fusion_rules.csv", index=False)
    per_task = (task[task.policy.isin(["static", "auth9", "auth8"])]
                .groupby(["policy", "task_id", "repeat"])
                .apply(lambda f: descriptive(f.assign(repeat=0), "y_score")["macro_f1"], include_groups=False)
                .groupby(["policy", "task_id"]).mean().unstack("policy"))
    per_task.to_csv(OUT / "e2_per_task.csv")
    return {"absolute": pd.DataFrame(rows), "contrasts": contrasts, "fusion": fusion_pairs, "chosen": chosen, "rules": rules}


def e3(weights_seed: int) -> dict:
    base = RUNS / "e3_competitive"
    task = normalise(pd.read_csv(base / "task_predictions.csv.gz", dtype={"subject_id": str}), "score_pd")
    fusion = normalise(pd.read_csv(base / "fusion_predictions.csv", dtype={"subject_id": str}), "score_pd")
    selections = pd.read_csv(base / "selections.csv")
    methods = ["lpq_static", "lpq_selected", "kinematic_svm", "resnet18_transfer"]
    participants, labels, _ = prepare(task)
    weights = stratified_weights(labels, RESAMPLES, weights_seed)
    rows, contrasts = [], []
    for task_set in ("all14", "graphomotor", "writing_drawing"):
        t = task[task.task_set == task_set]
        f = fusion[fusion.task_set == task_set]
        _, _, tcells = prepare(t)
        _, _, fcells = prepare(f)
        for endpoint, frame, grid in (("participant_fusion", f, fcells), ("task_mean", t, tcells)):
            for method in methods:
                rows.append({"task_set": task_set, "endpoint": endpoint, "method": method,
                             **absolute(frame[frame.method == method], weights, participants, grid)})
            pairs = [(f"{a} - {b}", frame[frame.method == a], frame[frame.method == b])
                     for i, a in enumerate(methods) for b in methods[i + 1:]]
            table = family(pairs, participants, grid, weights, 20260950 + len(contrasts))
            table.insert(0, "endpoint", endpoint)
            table.insert(0, "task_set", task_set)
            contrasts.append(table)
    chosen = selections[selections.method.isin(["lpq_selected", "resnet18_transfer"])]
    chosen = chosen.groupby(["task_set", "method", "encoding"]).size().rename("outer_units").reset_index()
    chosen["encoding"] = chosen.encoding.map(SHORT)
    absolute_table = pd.DataFrame(rows)
    contrast_table = pd.concat(contrasts, ignore_index=True)
    absolute_table.to_csv(OUT / "e3_absolute.csv", index=False)
    contrast_table.to_csv(OUT / "e3_contrasts.csv", index=False)
    chosen.to_csv(OUT / "e3_selected_encodings.csv", index=False)
    return {"absolute": absolute_table, "contrasts": contrast_table, "chosen": chosen}


def e4(weights_seed: int) -> dict:
    lpq = normalise(pd.read_csv(RUNS / "e1_encodings" / "task_predictions.csv.gz", dtype={"subject_id": str}), "y_score")
    frames = {f"lpq_svm__{e}": lpq[lpq.encoding == e] for e in ("speed_altitude_azimuth", "static")}
    for kind in ("small", "resnet18"):
        for encoding in ("speed_altitude_azimuth", "static"):
            path = RUNS / "e4_cnn" / f"{kind}__{encoding}" / "task_predictions.csv"
            if path.exists():
                frames[f"{kind}__{encoding}"] = normalise(pd.read_csv(path, dtype={"subject_id": str}), "y_score")
    participants, labels, cells = prepare(frames["lpq_svm__static"])
    weights = stratified_weights(labels, RESAMPLES, weights_seed)
    fused = {name: majority_fusion(frame, []).assign(y_score=lambda f: f.score) for name, frame in frames.items()}
    _, _, fcells = prepare(next(iter(fused.values())))
    rows = []
    for name, frame in frames.items():
        rows.append({"model": name, "endpoint": "task_mean", **absolute(frame, weights, participants, cells)})
        rows.append({"model": name, "endpoint": "participant_fusion", **absolute(fused[name], weights, participants, fcells)})
    wanted = [("small__speed_altitude_azimuth", "small__static"), ("resnet18__speed_altitude_azimuth", "resnet18__static"),
              ("small__speed_altitude_azimuth", "lpq_svm__speed_altitude_azimuth"),
              ("resnet18__speed_altitude_azimuth", "lpq_svm__speed_altitude_azimuth"),
              ("small__static", "lpq_svm__static"), ("resnet18__static", "lpq_svm__static")]
    wanted = [(a, b) for a, b in wanted if a in frames and b in frames]
    tables = []
    for endpoint, source, grid in (("participant_fusion", fused, fcells), ("task_mean", frames, cells)):
        table = family([(f"{a} - {b}", source[a], source[b]) for a, b in wanted], participants, grid, weights,
                       20260960 if endpoint == "task_mean" else 20260970)
        table.insert(0, "endpoint", endpoint)
        tables.append(table)
    per_task = pd.DataFrame({name: frame.groupby(["task_id", "repeat"])
                             .apply(lambda f: descriptive(f.assign(repeat=0), "y_score")["macro_f1"], include_groups=False)
                             .groupby("task_id").mean() for name, frame in frames.items()})
    absolute_table, contrast_table = pd.DataFrame(rows), pd.concat(tables, ignore_index=True)
    absolute_table.to_csv(OUT / "e4_absolute.csv", index=False)
    contrast_table.to_csv(OUT / "e4_contrasts.csv", index=False)
    per_task.to_csv(OUT / "e4_per_task.csv")
    return {"absolute": absolute_table, "contrasts": contrast_table, "per_task": per_task}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or ["e2", "e3", "e4"]
    pd.set_option("display.width", 250)
    for name, function, seed in (("e2", e2, 20260917), ("e3", e3, 20260918), ("e4", e4, 20260919)):
        if name in wanted:
            print(f"===== {name}")
            for key, table in function(seed).items():
                print(f"--- {key}")
                print(table.round(4).to_string(index=False) if isinstance(table, pd.DataFrame) else table)
    save_json({"analysed": wanted}, OUT / "manifest.json")


if __name__ == "__main__":
    main()
