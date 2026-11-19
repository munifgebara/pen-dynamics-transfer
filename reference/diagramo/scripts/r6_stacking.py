"""Addendum C (extension): stacked per-task classifiers under the paper's six-fold protocol.

Level 0: one standardized logistic regression per task on that task's block of a child-level
feature set. Level 1: logistic regression on the 14 task probabilities (optionally plus the
kinematic vector). Level-1 training inputs are out-of-fold probabilities from an inner 5-fold
split of the outer training children, so no child's own label shapes its meta-features.

Usage: r6_stacking.py <set> [<set> ...] [--seeds 0 1 2] [--with-kinematic]
"""

from __future__ import annotations

import argparse
import warnings

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import N_JOBS
from r2_paper_eval import CACHE, OUT, feature_set, splits


def level0(c: float = 0.01):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, class_weight="balanced"))


def meta_features(blocks: list[np.ndarray], y: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int):
    oof = np.zeros((len(train), len(blocks)))
    for inner_train, inner_test in StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y[train]):
        for b, block in enumerate(blocks):
            model = level0().fit(block[train[inner_train]], y[train[inner_train]])
            oof[inner_test, b] = model.predict_proba(block[train[inner_test]])[:, 1]
    test_features = np.column_stack([level0().fit(block[train], y[train]).predict_proba(block[test])[:, 1] for block in blocks])
    return oof, test_features


def job(sets: tuple[str, ...], with_kinematic: bool, seed: int, outer: int, y: np.ndarray) -> dict:  # noqa: D103
    warnings.filterwarnings("ignore")
    blocks = []
    for name in sets:
        matrix = feature_set(name)
        blocks.extend(np.split(matrix, 14, axis=1))
    train, test = splits(y, seed)[outer]
    oof, test_meta = meta_features(blocks, y, train, test, seed + 7 * outer)
    if with_kinematic:
        kinematic = feature_set("kinematic74")
        oof = np.hstack([oof, kinematic[train]])
        test_meta = np.hstack([test_meta, kinematic[test]])
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(oof, y[train])
    return {"set": "stack:" + "|".join(sets) + ("+kinematic74" if with_kinematic else ""), "classifier": "Stacking",
            "seed": seed, "outer": outer, "inner": -1, "index": test.tolist(),
            "y_pred": meta.predict(test_meta).astype(int).tolist(), "y_score": meta.predict_proba(test_meta)[:, 1].tolist()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--with-kinematic", action="store_true")
    parser.add_argument("--tag", default="all")
    args = parser.parse_args()
    cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
    y = cohort.group.astype(int).to_numpy()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=N_JOBS)(delayed(job)(tuple(args.sets), args.with_kinematic, s, o, y)
                                       for s in args.seeds for o in range(6))
    frame = pd.DataFrame(rows)
    name = rows[0]["set"].replace(":", "_").replace("|", "_")
    frame.to_pickle(CACHE / f"{args.tag}__{name}.pkl")
    print(name, "done", flush=True)


if __name__ == "__main__":
    import r6_stacking

    r6_stacking.main()
