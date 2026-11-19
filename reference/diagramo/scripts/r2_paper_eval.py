"""Addendum C2/C3: the paper's evaluation protocol for any child-level feature set.

A job is (feature set, classifier, split seed, outer fold, inner fold). Inner fold -1 fits on the
outer training children and predicts the outer test fold; inner folds 0..4 fit on the outer
training children minus that inner fold and predict it (used only for nested selection).
Results are cached per feature set so later calls only compute what is missing.

Usage: r2_paper_eval.py <set-group> [--seeds 0 1 ...] [--inner]
"""

from __future__ import annotations

import argparse
import time
import warnings
from functools import lru_cache
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from common import ENCODING_ORDER, N_JOBS, RUNS

OUT = RUNS / "paper"
CACHE = OUT / "cache"
CLASSIFIERS = ["SVM", "RandomForest", "XGBoost", "LightGBM", "AdaBoost", "LogisticRegression", "MLP"]
ENCODERS = ["resnet18", "resnet50", "efficientnet_b4", "vit_b_16", "vgg16"]


def make(name: str, seed: int):
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC())
    if name == "RandomForest":
        return RandomForestClassifier(random_state=seed, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(random_state=seed, n_jobs=1, verbosity=0)
    if name == "LightGBM":
        return LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1)
    if name == "AdaBoost":
        return AdaBoostClassifier(random_state=seed)
    if name == "LogisticRegression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    return make_pipeline(StandardScaler(), MLPClassifier(max_iter=1000, random_state=seed))


@lru_cache(maxsize=3)
def feature_set(name: str) -> np.ndarray:
    """Named child-level matrices; '+' concatenates sets (paper-style feature fusion)."""

    if "+" in name:
        return np.hstack([feature_set(part) for part in name.split("+")])
    if name == "kinematic74":
        with np.load(OUT / "kinematic74.npz") as archive:
            tensor = archive["features"]
        return tensor.reshape(len(tensor), -1)
    if name == "minimap_kinematic83":
        with np.load(OUT / "minimap_kinematic83.npz") as archive:
            return archive["features"]
    with np.load(OUT / f"{name}.npz") as archive:
        return archive["features"].astype(np.float64)


def splits(y: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(StratifiedKFold(6, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def job(set_name: str, classifier: str, seed: int, outer: int, inner: int, y: np.ndarray, subset: np.ndarray | None) -> dict:
    warnings.filterwarnings("ignore")
    X = feature_set(set_name)
    index = np.arange(len(y)) if subset is None else subset
    train, test = splits(y[index], seed)[outer]
    train, test = index[train], index[test]
    if inner >= 0:
        inner_train, inner_test = list(StratifiedKFold(5, shuffle=True, random_state=seed + 1000 + outer).split(train, y[train]))[inner]
        train, test = train[inner_train], train[inner_test]
    model = make(classifier, seed).fit(X[train], y[train])
    score = model.decision_function(X[test]) if hasattr(model, "decision_function") and classifier in ("SVM", "LogisticRegression") \
        else model.predict_proba(X[test])[:, 1]
    return {"set": set_name, "classifier": classifier, "seed": seed, "outer": outer, "inner": inner,
            "index": test.tolist(), "y_pred": model.predict(X[test]).astype(int).tolist(), "y_score": np.asarray(score, float).tolist()}


def run(set_names: list[str], seeds: list[int], inner: bool, tag: str, subset: np.ndarray | None = None) -> pd.DataFrame:
    cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
    y = cohort.group.astype(int).to_numpy()
    CACHE.mkdir(parents=True, exist_ok=True)
    frames = []
    for set_name in set_names:
        path = CACHE / f"{tag}__{set_name}.pkl"
        cached = pd.read_pickle(path) if path.exists() else pd.DataFrame(columns=["set", "classifier", "seed", "outer", "inner"])
        done = set(zip(cached.classifier, cached.seed, cached.outer, cached.inner))
        wanted = [(c, s, o, i) for c in CLASSIFIERS for s in seeds for o in range(6) for i in ([-1, 0, 1, 2, 3, 4] if inner else [-1])
                  if (c, s, o, i) not in done]
        if wanted:
            started = time.perf_counter()
            with parallel_config(backend="loky", inner_max_num_threads=1):
                rows = Parallel(n_jobs=N_JOBS, batch_size=1)(delayed(job)(set_name, c, s, o, i, y, subset) for c, s, o, i in wanted)
            cached = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
            cached.to_pickle(path)
            print(f"{tag} {set_name}: {len(wanted)} fits in {time.perf_counter() - started:.0f}s", flush=True)
        frames.append(cached)
    return pd.concat(frames, ignore_index=True)


GROUPS = {
    "kinematic": ["kinematic74"],
    "minimaps": [f"minimap_V3__{e}__{c}" for e in ENCODERS for c in ENCODING_ORDER],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("group")
    parser.add_argument("--sets", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--inner", action="store_true")
    parser.add_argument("--schools-only", action="store_true")
    args = parser.parse_args()
    sets = args.sets or GROUPS[args.group]
    subset, tag = None, "all"
    if args.schools_only:
        cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
        subset, tag = np.flatnonzero(cohort.site_type_ppp.to_numpy() == 0), "schools"
    run(sets, args.seeds, args.inner, tag, subset)


if __name__ == "__main__":
    import r2_paper_eval  # run from the importable module so workers can unpickle cached functions

    r2_paper_eval.main()
