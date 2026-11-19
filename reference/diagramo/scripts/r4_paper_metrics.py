"""Addendum C: summarize cached predictions as the paper does, over seeds, and nested.

Usage: r4_paper_metrics.py <tag> <set-name-pattern> [--family NAME]
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from r2_paper_eval import CACHE, OUT


def metrics(truth: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict:
    return {"acc": accuracy_score(truth, pred), "f1_macro": f1_score(truth, pred, average="macro"),
            "f1_weighted": f1_score(truth, pred, average="weighted"), "auc": roc_auc_score(truth, score)}


def pooled(frame: pd.DataFrame, y: np.ndarray) -> dict:
    index = np.concatenate(frame["index"].to_list())
    pred = np.concatenate(frame["y_pred"].to_list())
    score = np.concatenate(frame["y_score"].to_list())
    return metrics(y[index], pred, score)


def load(tag: str, pattern: str) -> pd.DataFrame:
    frames = [pd.read_pickle(p) for p in sorted(CACHE.glob(f"{tag}__*.pkl")) if re.search(pattern, p.stem.split("__", 1)[1])]
    return pd.concat(frames, ignore_index=True)


def summarize(tag: str, pattern: str, label: str) -> dict:
    cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
    y = cohort.group.astype(int).to_numpy()
    data = load(tag, pattern)
    outer = data[data.inner == -1]
    per_seed = pd.DataFrame([{"set": s, "classifier": c, "seed": seed, **pooled(g, y)}
                             for (s, c, seed), g in outer.groupby(["set", "classifier", "seed"])])
    paper = per_seed[per_seed.seed == 0].sort_values("acc", ascending=False)
    over_seeds = (per_seed.groupby(["set", "classifier"])[["acc", "f1_macro", "f1_weighted", "auc"]]
                  .agg(["mean", "std"]).sort_values(("acc", "mean"), ascending=False))
    nested_rows, choices = [], []
    inner = data[data.inner >= 0]
    for seed in sorted(inner.seed.unique()):
        folds = []
        for fold in range(6):
            current = inner[(inner.seed == seed) & (inner.outer == fold)]
            if current.empty:
                continue
            scores = {key: pooled(g, y)["acc"] for key, g in current.groupby(["set", "classifier"])}
            best = max(scores, key=scores.get)
            choices.append({"seed": seed, "outer": fold, "set": best[0], "classifier": best[1], "inner_acc": scores[best]})
            folds.append(outer[(outer.seed == seed) & (outer.outer == fold) & (outer.set == best[0]) & (outer.classifier == best[1])])
        if len(folds) == 6:
            nested_rows.append({"seed": seed, **pooled(pd.concat(folds), y)})
    nested = pd.DataFrame(nested_rows)
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", label)
    per_seed.to_csv(OUT / f"metrics_{tag}_{safe}_per_seed.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / f"metrics_{tag}_{safe}_nested_choices.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"===== {tag} / {label}")
    print("--- paper-style (seed 0, best 5 by test accuracy)")
    print(paper.head(5).round(3).to_string(index=False))
    print("--- mean ± sd over seeds (top 8)")
    print(over_seeds.head(8).round(3).to_string())
    if not nested.empty:
        print(f"--- nested selection ({len(nested)} seeds)")
        print(nested[["acc", "f1_macro", "f1_weighted", "auc"]].agg(["mean", "std"]).round(3).to_string())
        print(pd.DataFrame(choices).groupby(["set", "classifier"]).size().sort_values(ascending=False).head(8).to_string())
    return {"paper": paper, "over_seeds": over_seeds, "nested": nested}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("pattern")
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    summarize(args.tag, args.pattern, args.label or args.pattern)


if __name__ == "__main__":
    main()
