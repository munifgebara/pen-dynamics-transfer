"""Addendum A of `protocols/PROTOCOL-chartraj.md` — the 20-class character problem.

The three declared character pairs confirmed the registered direction but under a ceiling: every
arm sat above 0.98, so no large gain was arithmetically possible. This step restores headroom the
only way that does not amount to picking a harder task after seeing a metric: it uses the
canonical form of the dataset, all 20 characters at once, over all 2,858 recordings.

Deliberately standalone. The shared evaluation machinery is written for a binary endpoint — the
participant bootstrap, the swap randomisation and the majority fusion all assume two classes — so
reusing it here would mean changing it, and changing it would put every other cohort's numbers at
risk. The design below mirrors it instead: same seeds, same grid, same nested structure, and a
paired test across outer folds in place of the bootstrap.

    .venv/Scripts/python scripts/x4_chartraj_multiclass.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    CONFIRMATION, COHORTS, N_JOBS, SVM_SEARCH, VALIDATION, save_json,
)

from pdhms_restart.evaluation import candidates_from_config, make_model  # noqa: E402
from pdhms_restart.lpq import extract  # noqa: E402
from pdhms_restart.static_image import StaticRenderConfig, render_static_array  # noqa: E402
from pdhms_restart.dynamic_image import DynamicRenderConfig, render_dynamic_array  # noqa: E402


COHORT = COHORTS["chartraj"]
REPRESENTATIONS = ("static", "speed", "pressure")
OUT = COHORT.out_dir("x4_multiclass")


def describe(sample, representation: str) -> np.ndarray:
    """LPQ-RGB descriptor of one recording under one representation."""

    with threadpool_limits(1):
        points = COHORT.load(sample)
        if representation == "static":
            raster = render_static_array(points, StaticRenderConfig())
        else:
            raster = render_dynamic_array(points, representation, DynamicRenderConfig())[0]
        return extract(raster)


def build() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Every recording of all 20 characters, described under each representation."""

    samples = []
    for path in sorted((COHORT.root / "samples").glob("*.txt")):
        character = path.stem.split("_")[0]
        samples.append((path, character))

    class Row:
        def __init__(self, path):
            self.path = path

    metadata = pd.DataFrame(
        {"recording": [p.stem for p, _ in samples], "character": [c for _, c in samples]}
    )
    features: dict[str, np.ndarray] = {}
    for representation in REPRESENTATIONS:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            rows = Parallel(n_jobs=N_JOBS, batch_size=16, verbose=1)(
                delayed(describe)(Row(path), representation) for path, _ in samples
            )
        features[representation] = np.vstack(rows).astype(np.float64)
    return metadata, features


def fold_scores(
    truth: np.ndarray, matrix: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int
) -> float:
    """Macro F1 on one outer fold, model chosen on inner folds of the training part."""

    with threadpool_limits(1):
        models = [make_model(candidate) for candidate in candidates_from_config(SVM_SEARCH)]
        inner = StratifiedKFold(
            n_splits=VALIDATION["inner_folds"], shuffle=True, random_state=seed
        )
        best = (-1.0, 0)
        for index, model in enumerate(models):
            values = []
            for a, b in inner.split(matrix[train], truth[train]):
                fitted = model.fit(matrix[train][a], truth[train][a])
                values.append(
                    f1_score(truth[train][b], fitted.predict(matrix[train][b]), average="macro")
                )
            score = float(np.mean(values))
            if score > best[0]:
                best = (score, index)
        fitted = models[best[1]].fit(matrix[train], truth[train])
        return float(f1_score(truth[test], fitted.predict(matrix[test]), average="macro"))


def evaluate(truth: np.ndarray, features: dict[str, np.ndarray], design: dict) -> pd.DataFrame:
    """One row per representation and outer fold."""

    jobs = []
    for repeat in range(design["repeats"]):
        splitter = StratifiedKFold(
            n_splits=design["outer_folds"],
            shuffle=True,
            random_state=design["master_seed"] + repeat,
        )
        for fold, (train, test) in enumerate(splitter.split(np.zeros(len(truth)), truth)):
            seed = design["master_seed"] + 1000 * repeat + fold
            for representation in REPRESENTATIONS:
                jobs.append((representation, repeat, fold, train, test, seed))

    with parallel_config(backend="loky", inner_max_num_threads=1):
        scores = Parallel(n_jobs=N_JOBS, verbose=1)(
            delayed(fold_scores)(truth, features[representation], train, test, seed)
            for representation, _, _, train, test, seed in jobs
        )
    return pd.DataFrame(
        {
            "representation": [job[0] for job in jobs],
            "repeat": [job[1] for job in jobs],
            "outer_fold": [job[2] for job in jobs],
            "macro_f1": scores,
        }
    )


def main() -> None:
    started = time.perf_counter()
    metadata, features = build()
    characters = sorted(metadata.character.unique())
    truth = metadata.character.map({c: i for i, c in enumerate(characters)}).to_numpy()
    print(f"{len(metadata)} recordings, {len(characters)} classes: {''.join(characters)}")

    results = {}
    for name, design in (("screening", VALIDATION), ("confirmation", CONFIRMATION)):
        frame = evaluate(truth, features, design)
        frame.to_csv(OUT / f"{name}_folds.csv", index=False)
        summary = frame.groupby("representation").macro_f1.agg(["mean", "std"]).round(4)
        print(f"\n--- {name} ---")
        print(summary.to_string())

        wide = frame.pivot_table(
            index=["repeat", "outer_fold"], columns="representation", values="macro_f1"
        )
        contrasts = []
        for representation in REPRESENTATIONS:
            if representation == "static":
                continue
            delta = wide[representation] - wide["static"]
            statistic, p_value = wilcoxon(wide[representation], wide["static"])
            contrasts.append(
                {
                    "contrast": f"{representation} - static",
                    "mean_delta": float(delta.mean()),
                    "delta_low": float(delta.min()),
                    "delta_high": float(delta.max()),
                    "wilcoxon_statistic": float(statistic),
                    "p_value": float(p_value),
                }
            )
        contrast_frame = pd.DataFrame(contrasts)
        contrast_frame.to_csv(OUT / f"{name}_contrasts.csv", index=False)
        print(contrast_frame.round(4).to_string(index=False))
        results[name] = {
            "macro_f1": summary["mean"].to_dict(),
            "contrasts": contrast_frame.to_dict("records"),
        }

    save_json(
        {
            "recordings": int(len(metadata)),
            "classes": characters,
            "representations": list(REPRESENTATIONS),
            "results": results,
            "seconds": round(time.perf_counter() - started, 1),
        },
        OUT / "manifest.json",
    )


if __name__ == "__main__":
    main()
