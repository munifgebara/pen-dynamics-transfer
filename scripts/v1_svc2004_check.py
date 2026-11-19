"""Verification — does the pipeline read and render the seven PaHaW-style channels correctly?

SVC2004 Task 2 carries exactly the channel set the nine encodings need, with labels that are
genuine versus skilled forgery. It is a regression test, not a study, so the participant-level
protocol does **not** apply: every writer contributes recordings of both classes, which is the
one thing the paper's design forbids.

What runs instead: genuine versus forged, LPQ + SVM, split by **writer** with 5-fold
`GroupKFold` so no writer is in training and test at once, hyperparameters chosen on a 3-fold
inner split of the training writers. Reported per encoding, with the pass criteria from
`protocols/PROTOCOL-svc2004.md`.

    .venv/Scripts/python scripts/v1_svc2004_check.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    COHORTS, N_JOBS, SVM_SEARCH, VALIDATION, load_features, load_metadata, save_json,
)

from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from pdhms_restart.evaluation import candidates_from_config  # noqa: E402


COHORT = COHORTS["svc2004"]
OUTER_FOLDS = 5
INNER_FOLDS = 3

#: Verification-only deviation, recorded in `protocols/PROTOCOL-svc2004.md`.
#:
#: The paper's grid was written for cohorts of 100-600 recordings. SVC2004 has 1,600, and
#: `SVC(kernel="linear", C=100)` on 1,280 training signatures of 768 dimensions does not
#: converge in any practical time with libsvm's default unbounded iteration count - one such
#: fit ran for over twenty minutes while the other eight encodings had finished. A cap is
#: applied here and nowhere else: this cohort decides nothing clinical, and an unconverged
#: linear SVM is a worse verification than a capped one.
MAX_ITER = 2_000_000


def model_for(candidate) -> object:
    """The paper's pipeline for one candidate, with the iteration cap of this check."""

    return make_pipeline(
        StandardScaler(),
        SVC(
            kernel=candidate.kernel,
            C=candidate.c,
            gamma=candidate.gamma,
            class_weight="balanced",
            max_iter=MAX_ITER,
        ),
    )


def writer_of(subject_id: str) -> str:
    return subject_id.split("S")[0]


def fold_scores(variant: str, metadata: pd.DataFrame, groups: np.ndarray, truth: np.ndarray) -> dict:
    """Writer-independent genuine-vs-forged macro F1 for one rendered variant."""

    with threadpool_limits(1):
        features = load_features(COHORT, f"{variant}_lpq_rgb")
        candidates = candidates_from_config(SVM_SEARCH)
        outer = GroupKFold(n_splits=OUTER_FOLDS)
        predicted = np.zeros_like(truth)
        scores = np.zeros(len(truth), dtype=float)
        for train, test in outer.split(features, truth, groups):
            inner = StratifiedGroupKFold(
                n_splits=INNER_FOLDS, shuffle=True, random_state=VALIDATION["master_seed"]
            )
            best = (-1.0, candidates[0])
            for candidate in candidates:
                values = []
                for a, b in inner.split(features[train], truth[train], groups[train]):
                    model = model_for(candidate).fit(features[train][a], truth[train][a])
                    values.append(
                        f1_score(
                            truth[train][b],
                            model.predict(features[train][b]),
                            average="macro",
                            labels=[0, 1],
                            zero_division=0,
                        )
                    )
                value = float(np.mean(values))
                if value > best[0]:
                    best = (value, candidate)
            model = model_for(best[1]).fit(features[train], truth[train])
            predicted[test] = model.predict(features[test])
            scores[test] = model.decision_function(features[test])
    return {
        "variant": variant,
        "macro_f1": float(f1_score(truth, predicted, average="macro", labels=[0, 1], zero_division=0)),
        "accuracy": float(np.mean(predicted == truth)),
        "roc_auc": float(roc_auc_score(truth, scores)),
    }


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata(COHORT)
    audit = pd.read_csv(COHORT.out_dir("audit") / "dataset_audit.csv")
    truth = (metadata.label.to_numpy() == COHORT.positive_label).astype(int)
    groups = np.array([writer_of(value) for value in metadata.subject_id])
    variants = [f"V0_{encoding}" for encoding in COHORT.encodings]
    print(f"SVC2004: {len(metadata)} signatures, {len(set(groups))} writers, {len(variants)} encodings")

    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=min(N_JOBS, len(variants)), verbose=1)(
            delayed(fold_scores)(variant, metadata, groups, truth) for variant in variants
        )
    summary = pd.DataFrame(rows)
    summary["encoding"] = [COHORT.short(variant.split("_", 1)[1]) for variant in summary.variant]
    out = COHORT.out_dir("v1_verification")
    summary.to_csv(out / "summary.csv", index=False)

    # The pass criteria are the ones `protocols/PROTOCOL-svc2004.md` declares, namely that
    # nothing fails to render and that the labels are not at chance for *every* encoding.
    # Static at chance is the expected outcome, not a failure: a skilled forgery is drawn to
    # match the static shape and to differ in the dynamics, which is what this cohort exists
    # to verify. An earlier version of this script demanded every encoding above 0.55, which
    # contradicted the protocol's own reasoning; it is corrected here.
    static_score = float(summary.loc[summary.encoding == "static", "macro_f1"].iloc[0])
    dynamic = summary[summary.encoding != "static"]
    checks = {
        "all_declared_counts_match": bool(audit.count_matches.all()),
        "all_values_finite": bool(audit.finite.all()),
        "all_states_binary": bool(audit.state_values_valid.all()),
        "undocumented_status_samples": int(audit.undocumented_status_samples.sum()),
        "signatures_without_contact_segments": int((audit.surface_segments == 0).sum()),
        "variants_rendered": len(variants) * 2,
        "some_encoding_above_chance": bool((summary.macro_f1 > 0.55).any()),
        "every_dynamic_encoding_above_static": bool((dynamic.macro_f1 > static_score).all()),
        "best_encoding": summary.loc[summary.macro_f1.idxmax(), "encoding"],
        "static_macro_f1": static_score,
        "best_macro_f1": float(summary.macro_f1.max()),
        "seconds": round(time.perf_counter() - started, 1),
    }
    checks["passes"] = (
        checks["all_declared_counts_match"]
        and checks["all_values_finite"]
        and checks["all_states_binary"]
        and checks["signatures_without_contact_segments"] == 0
        and checks["some_encoding_above_chance"]
    )
    save_json(checks, out / "verification.json")
    print(summary[["encoding", "macro_f1", "accuracy", "roc_auc"]].round(4).to_string(index=False))
    print()
    for key, value in checks.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
