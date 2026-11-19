"""Addendum A: participant-level summaries and the declared contrasts."""

from __future__ import annotations

import pandas as pd

from common import RUNS, SHORT
from stats import bootstrap_ci, descriptive, holm, paired_test, prepare, stratified_weights

OUT = RUNS / "x3_fusion"
RESAMPLES = 10_000


def frame(predictions: pd.DataFrame, variant: str, fusion: str) -> pd.DataFrame:
    return predictions[(predictions.variant == variant) & (predictions.fusion == fusion)].assign(task_id=0)


def main() -> None:
    pd.set_option("display.width", 250)
    predictions = pd.read_csv(OUT / "participant_predictions.csv", dtype={"subject_id": str})
    configs = pd.read_csv(OUT / "configs.csv")
    # Probability-mean fusion of the fine-tuned ResNet18 (E4), from saved task probabilities.
    for encoding in ("speed_altitude_azimuth", "static"):
        tasks = pd.read_csv(RUNS / "e4_cnn" / f"resnet18__{encoding}" / "task_predictions.csv", dtype={"subject_id": str})
        fused = (tasks.groupby(["repeat", "outer_fold", "subject_id"])
                 .agg(y_true=("y_true", "first"), y_score=("y_score", "mean")).reset_index())
        fused["y_pred"] = (fused.y_score >= 0.5).astype(int)
        predictions = pd.concat([predictions, fused.assign(variant=f"E4_finetuned_{SHORT[encoding]}",
                                                           fusion="probability_mean", encoding=encoding)])
    participants, labels, _ = prepare(frame(predictions, "V0", "majority"))
    cells = [(r, 0) for r in range(1, 6)]
    weights = stratified_weights(labels, RESAMPLES, 20261001)
    rows = []
    for (variant, fusion), _ in predictions.groupby(["variant", "fusion"], sort=False):
        current = frame(predictions, variant, fusion)
        value, low, high = bootstrap_ci(current, weights, participants, cells)
        rows.append({"variant": variant, "fusion": fusion, "macro_f1": value, "ci_low": low, "ci_high": high,
                     **{k: v for k, v in descriptive(current, "y_score").items() if k != "macro_f1"}})
    absolute = pd.DataFrame(rows)
    absolute.to_csv(OUT / "absolute.csv", index=False)

    reference = frame(predictions, "V0", "majority")
    declared = [("nested best - V0 majority", "nested", "best_inner"), ("V0 probability mean - V0 majority", "V0", "probability_mean"),
                ("V0 early fusion - V0 majority", "V0", "early_fusion"), ("V1 majority - V0 majority", "V1", "majority"),
                ("V2 majority - V0 majority", "V2", "majority")]
    contrasts = []
    for index, (name, variant, fusion) in enumerate(declared):
        contrasts.append({"contrast": name, **paired_test(frame(predictions, variant, fusion), reference, participants,
                                                          cells, RESAMPLES, 20261010 + index, weights)})
    contrasts = pd.DataFrame(contrasts)
    contrasts["p_holm"] = holm(contrasts.p_value.tolist())
    contrasts.to_csv(OUT / "contrasts.csv", index=False)

    width = []
    for fusion in ("majority", "probability_mean", "early_fusion"):
        for thick, thin in (("V1", "V0"), ("V3", "V2")):
            width.append({"fusion": fusion, "contrast": f"{thick} - {thin}",
                          **paired_test(frame(predictions, thick, fusion), frame(predictions, thin, fusion),
                                        participants, cells, RESAMPLES, 20261020 + len(width), weights)})
    width = pd.DataFrame(width)
    width.to_csv(OUT / "width_screen.csv", index=False)

    chosen = configs[configs.chosen].groupby(["variant", "fusion"]).size().rename("outer_units").reset_index()
    encodings = configs.groupby(["variant", "fusion", "encoding"]).size().rename("outer_units").reset_index()
    encodings["encoding"] = encodings.encoding.map(lambda e: SHORT.get(e, e))
    chosen.to_csv(OUT / "nested_choices.csv", index=False)
    encodings.to_csv(OUT / "encoding_choices.csv", index=False)
    inner = configs.groupby(["variant", "fusion"]).inner_participant_macro_f1.mean().rename("mean_inner_macro_f1").reset_index()
    inner.to_csv(OUT / "inner_scores.csv", index=False)
    for title, table in (("absolute", absolute), ("declared contrasts", contrasts), ("width screen", width),
                         ("nested choices", chosen), ("inner scores", inner), ("encodings", encodings)):
        print(f"--- {title}")
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
