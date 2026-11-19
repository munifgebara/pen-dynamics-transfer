"""Addendum E: Diaz et al. (2019) evaluation — nested feature selection, five classifiers, 10-fold CV.

A job is (variant, seed, outer fold, inner fold, task); inner fold -1 trains on the outer training
participants and predicts the outer test fold, inner folds 0..4 split the outer training
participants (used only by the nested estimate). Each job ranks the 24,576 features on its training
participants and fits the five classifiers for every n in the grid.

Usage: d2_diaz_eval.py fit --variants ... --seeds ... [--inner]
       d2_diaz_eval.py report
"""

from __future__ import annotations

import argparse
import time
import warnings
from functools import lru_cache
from itertools import product

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import N_JOBS, RUNS

OUT = RUNS / "diaz"
CACHE = OUT / "cache"
N_GRID = [10, 50, 100, 500, 1000]
CLASSIFIERS = ["SVM_linear", "SVM_RBF", "RF", "ET", "ADA"]
PAPER = {"velocity_inair": 86.67, "velocity": 81.25, "static": 72.50}


# Kinematic attributes span many orders of magnitude (jerk ~1e7); Diaz standardize their dynamic
# features before classification, and without it the C=1 linear SVM does not converge.
SCALED = ("kinematic83",)


def make(name: str, seed: int, variant: str = ""):
    model = _make(name, seed)
    return make_pipeline(StandardScaler(), model) if variant in SCALED else model


def _make(name: str, seed: int):
    return {"SVM_linear": lambda: SVC(kernel="linear", C=1.0),
            "SVM_RBF": lambda: SVC(kernel="rbf", C=1.0, gamma="auto"),
            "RF": lambda: RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=1),
            "ET": lambda: ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=1),
            "ADA": lambda: AdaBoostClassifier(n_estimators=500, random_state=seed)}[name]()


@lru_cache(maxsize=1)
def tensor(variant: str) -> np.ndarray:
    with np.load(OUT / f"features_{variant}.npz") as archive:
        return archive["features"]


def labels() -> np.ndarray:
    return pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str}).label.eq("HD").astype(int).to_numpy()


def stump_accuracy(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Best single-threshold training accuracy per column (either polarity)."""

    order = np.argsort(X, axis=0, kind="stable")
    ys = y[order]
    positives = np.cumsum(ys, axis=0)
    counts = np.arange(1, len(y) + 1)[:, None]
    total_pos = y.sum()
    total_neg = len(y) - total_pos
    # predict negative for the first k sorted samples, positive for the rest
    correct = (counts - positives) + (total_pos - positives)
    correct = np.vstack([np.full((1, X.shape[1]), total_pos), correct])
    best = np.maximum(correct.max(axis=0), (len(y) - correct).max(axis=0))
    constant = np.ptp(X, axis=0) == 0
    best = best / len(y)
    best[constant] = max(total_pos, total_neg) / len(y)
    return best


def splits(y: np.ndarray, seed: int, outer: int, inner: int) -> tuple[np.ndarray, np.ndarray]:
    train, test = list(StratifiedKFold(10, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))[outer]
    if inner >= 0:
        a, b = list(StratifiedKFold(5, shuffle=True, random_state=seed * 100 + outer).split(train, y[train]))[inner]
        train, test = train[a], train[b]
    return train, test


def job(variant: str, seed: int, outer: int, inner: int, task: int) -> list[dict]:
    warnings.filterwarnings("ignore")
    y = labels()
    X = tensor(variant)[:, task, :].astype(np.float64)
    train, test = splits(y, seed, outer, inner)
    ranking = np.argsort(-stump_accuracy(X[train], y[train]), kind="stable")
    rows = []
    for n, name in product(N_GRID, CLASSIFIERS):
        columns = ranking[:n]
        model = make(name, seed, variant).fit(X[train][:, columns], y[train])
        score = model.decision_function(X[test][:, columns]) if name.startswith("SVM") else model.predict_proba(X[test][:, columns])[:, 1]
        rows.append({"variant": variant, "seed": seed, "outer": outer, "inner": inner, "task": task + 1, "n": n,
                     "classifier": name, "index": test.tolist(), "y_pred": model.predict(X[test][:, columns]).tolist(),
                     "y_score": np.asarray(score, float).tolist()})
    return rows


def fit(variants: list[str], seeds: list[int], inner: bool) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        for seed in seeds:
            path = CACHE / f"{variant}__seed{seed}{'__inner' if inner else ''}.pkl"
            if path.exists():
                continue
            started = time.perf_counter()
            jobs = [(variant, seed, o, i, t) for o in range(10) for i in ([0, 1, 2, 3, 4] if inner else [-1]) for t in range(8)]
            with parallel_config(backend="loky", inner_max_num_threads=1):
                results = Parallel(n_jobs=N_JOBS)(delayed(job)(*j) for j in jobs)
            pd.DataFrame([row for rows in results for row in rows]).to_pickle(path)
            print(f"{path.name}: {len(jobs)} jobs {time.perf_counter() - started:.0f}s", flush=True)


def fold_accuracy(frame: pd.DataFrame, y: np.ndarray) -> float:
    """Mean over folds of per-fold accuracy (the paper's reporting)."""

    return float(np.mean([np.mean(np.asarray(r.y_pred) == y[np.asarray(r.index)]) for r in frame.itertuples()]))


def vote(frames: list[pd.DataFrame], y: np.ndarray) -> dict:
    """Majority vote of task models, fold by fold; accuracy averaged over folds as in the paper."""

    per_fold, truth_all, frac_all = [], [], []
    for fold in sorted(frames[0].outer.unique()):
        rows = [f[f.outer == fold].iloc[0] for f in frames]
        index = np.asarray(rows[0]["index"])
        fraction = np.mean([np.asarray(r["y_pred"]) for r in rows], axis=0)
        pred = (fraction > 0.5).astype(int)
        per_fold.append(np.mean(pred == y[index]))
        truth_all.extend(y[index]); frac_all.extend(fraction)
    truth, frac = np.asarray(truth_all), np.asarray(frac_all)
    pred = (frac > 0.5).astype(int)
    return {"accuracy": 100 * float(np.mean(per_fold)), "auc": 100 * roc_auc_score(truth, frac),
            "sensitivity": 100 * float(np.mean(pred[truth == 1] == 1)), "specificity": 100 * float(np.mean(pred[truth == 0] == 0))}


def paper_style(outer: pd.DataFrame, y: np.ndarray) -> tuple[dict, pd.DataFrame]:
    table = (outer.groupby(["task", "classifier"]).apply(lambda f: fold_accuracy(f, y), include_groups=False)
             .rename("accuracy").reset_index())
    best = table.sort_values("accuracy", ascending=False).drop_duplicates("task")
    top5 = best.head(5)
    frames = [outer[(outer.task == r.task) & (outer.classifier == r.classifier)] for r in top5.itertuples()]
    return vote(frames, y), top5


def nested(outer: pd.DataFrame, inner: pd.DataFrame, y: np.ndarray) -> dict:
    """Classifier per task and five tasks chosen from inner-CV accuracy of the training participants."""

    frames = []
    chosen = []
    for fold in range(10):
        current = inner[inner.outer == fold]
        pooled = {}
        for (task, name), f in current.groupby(["task", "classifier"]):
            index = np.concatenate(f["index"].to_list()); pred = np.concatenate(f["y_pred"].to_list())
            pooled[(task, name)] = np.mean(pred == y[index])
        best = {}
        for (task, name), acc in pooled.items():
            if acc > best.get(task, (-1, None))[0]:
                best[task] = (acc, name)
        top5 = sorted(best.items(), key=lambda kv: -kv[1][0])[:5]
        chosen.append([(t, c) for t, (_, c) in top5])
        fold_rows = [outer[(outer.outer == fold) & (outer.task == t) & (outer.classifier == c)] for t, (_, c) in top5]
        frames.append(fold_rows)
    per_fold, truth_all, frac_all = [], [], []
    for fold_rows in frames:
        rows = [f.iloc[0] for f in fold_rows]
        index = np.asarray(rows[0]["index"])
        fraction = np.mean([np.asarray(r["y_pred"]) for r in rows], axis=0)
        per_fold.append(np.mean((fraction > 0.5) == y[index]))
        truth_all.extend(y[index]); frac_all.extend(fraction)
    truth, frac = np.asarray(truth_all), np.asarray(frac_all)
    pred = (frac > 0.5).astype(int)
    return {"accuracy": 100 * float(np.mean(per_fold)), "auc": 100 * roc_auc_score(truth, frac),
            "sensitivity": 100 * float(np.mean(pred[truth == 1] == 1)), "specificity": 100 * float(np.mean(pred[truth == 0] == 0))}


def report() -> None:
    y = labels()
    rows, tables, nested_rows = [], [], []
    for path in sorted(CACHE.glob("*__seed*.pkl")):
        if path.stem.endswith("__inner"):
            continue
        data = pd.read_pickle(path)
        variant, seed = data.variant.iloc[0], int(data.seed.iloc[0])
        inner_path = CACHE / f"{path.stem}__inner.pkl"
        inner = pd.read_pickle(inner_path) if inner_path.exists() else None
        for n in N_GRID:
            outer = data[data.n == n]
            result, top5 = paper_style(outer, y)
            rows.append({"variant": variant, "seed": seed, "n": n, **result,
                         "top5": "; ".join(f"T{r.task}:{r.classifier}" for r in top5.itertuples())})
            if seed == 0:
                table = (outer.groupby(["task", "classifier"]).apply(lambda f: 100 * fold_accuracy(f, y), include_groups=False)
                         .unstack("classifier")[CLASSIFIERS].round(2))
                table.insert(0, "n", n); table.insert(0, "variant", variant)
                tables.append(table.reset_index())
            if inner is not None:
                nested_rows.append({"variant": variant, "seed": seed, "n": n, **nested(outer, inner[inner.n == n], y)})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "paper_style_ensembles.csv", index=False)
    pd.concat(tables).to_csv(OUT / "task_classifier_accuracy_seed0.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print("=== paper-style ensemble, seed 0 (reported: velocity_inair 86.67, velocity 81.25, static 72.50)")
    print(summary[summary.seed == 0].round(2).to_string(index=False))
    print("=== paper-style ensemble over seeds")
    print(summary.groupby(["variant", "n"])[["accuracy", "auc", "sensitivity", "specificity"]].agg(["mean", "std", "max"]).round(2).to_string())
    if nested_rows:
        nested_frame = pd.DataFrame(nested_rows)
        nested_frame.to_csv(OUT / "nested_ensembles.csv", index=False)
        print("=== nested (classifier and tasks chosen inside training)")
        print(nested_frame.groupby(["variant", "n"])[["accuracy", "auc", "sensitivity", "specificity"]].agg(["mean", "std"]).round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fit", "report"])
    parser.add_argument("--variants", nargs="*", default=["velocity_inair", "velocity", "static"])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--inner", action="store_true")
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.variants, args.seeds, args.inner)
    else:
        report()


if __name__ == "__main__":
    import d2_diaz_eval

    d2_diaz_eval.main()
