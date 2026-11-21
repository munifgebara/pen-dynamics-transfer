"""Addendum G — the split-to-split spread of the headline margin, measured.

Everything in this study is read through one constant: a difference below 0.03 macro F1 is no
detectable difference. That constant was inherited from the VISAPP work and never estimated here,
because only two master seeds exist (screening 20261119, confirmation 20261219) and two seeds give
one difference per cohort. One difference is not a spread.

This step runs the four competitive arms of Experiment 3 under the twenty fresh master seeds fixed
in Addendum G, reusing the feature archives already in `runs/*/features/`. Nothing is rendered and
no feature is recomputed; no arm is added and no selection rule changes. The only thing that varies
is the participant-stratified assignment of subjects to outer and inner folds.

It writes only new paths, so no existing result can be overwritten:

    runs/<cohort>/splits/g1_<seed>.json
    runs/<cohort>/g1_split_noise/<seed>/
    runs/parkinsonhw/g1_split_noise_clean/<seed>/

and it is resumable: a (cohort, seed) pair whose `summary.csv` already exists is skipped, so a
crash four hours in does not cost the first four hours.

    .venv/Scripts/python scripts/g1_split_noise.py              # every cohort variant
    .venv/Scripts/python scripts/g1_split_noise.py zhu drotar   # a subset, same seeds

Read the result with `scripts/g2_split_noise_report.py`, which applies the reading rule the
addendum fixes before any of this was run.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a1_parkinsonhw_source import SOURCE_POSITIVE, annotated_metadata, evaluate  # noqa: E402
from common import COHORTS, Cohort, load_metadata, resolve_cohorts, save_json  # noqa: E402
from h5_competitive import ARMS, run  # noqa: E402

from pdhms_restart.evaluation import build_splits  # noqa: E402

#: Twenty consecutive integers, fixed in Addendum G before the run so that the list cannot be
#: curated once the answers are visible. None may be dropped, whatever it returns.
SEEDS = tuple(range(20270101, 20270121))

#: The design is the one every other step uses; only `master_seed` varies.
DESIGN = {"repeats": 5, "outer_folds": 5, "inner_folds": 3}

STEP = "g1_split_noise"
CLEAN_STEP = "g1_split_noise_clean"


def cohort_seed(cohort: Cohort, seed: int) -> None:
    """One cohort under one seed, through the ordinary competitive runner."""

    out = cohort.step_dir(f"{STEP}/{seed}")
    if (out / "summary.csv").exists():
        print(f"  {cohort.name} @ {seed}: already done, skipping", flush=True)
        return

    # The split file is built here rather than in h1 so that h1's outputs stay exactly the ones
    # the re-run reproduced. `build_splits` is the same function h1 calls, and it asserts
    # participant disjointness itself.
    #
    # Read the metadata through `load_metadata`, never through a bare `read_csv`. It forces
    # `subject_id` to str, and PaHaW's identifiers are zero-padded: `read_csv` infers int64 and
    # turns "00001" into 1, so the split file would name subjects that `unit` -- which does use
    # `load_metadata` -- cannot find. That mismatch does not produce a wrong number, it empties
    # every training fold, but it is silent until something downstream divides by zero.
    metadata = load_metadata(cohort)
    splits = build_splits(metadata, master_seed=seed, **DESIGN)

    # Fail here, loudly, rather than inside a worker twenty minutes later.
    known = set(metadata.subject_id.astype(str))
    named = {str(s) for outer in splits["outer_splits"] for s in outer["train_subject_ids"]}
    missing = named - known
    if missing:
        raise AssertionError(
            f"{cohort.name}: {len(missing)} of {len(named)} split subjects are absent from the "
            f"metadata, e.g. {sorted(missing)[:3]} -- the two sides read `subject_id` differently"
        )

    save_json(splits, cohort.out_dir("splits") / f"g1_{seed}.json")
    run(cohort, f"g1_{seed}", f"{STEP}/{seed}", ARMS)


def parkinsonhw_clean_seed(seed: int) -> None:
    """The clean ParkinsonHW sub-cohort under one seed.

    This is the variant the paper reports for that base, so leaving it out would measure the
    spread of a number nobody reads. It goes through `evaluate`, which builds its own splits from
    the design, rather than through the runner above.
    """

    cohort = COHORTS["parkinsonhw"]
    out = cohort.step_dir(f"{CLEAN_STEP}/{seed}")
    if (out / "summary.csv").exists():
        print(f"  parkinsonhw-clean @ {seed}: already done, skipping", flush=True)
        return

    metadata = annotated_metadata()
    rows = np.flatnonzero(
        (metadata.source_dir.to_numpy() == SOURCE_POSITIVE)
        | (metadata.label.to_numpy() == cohort.negative_label)
    )
    evaluate(
        metadata,
        rows,
        "label",
        cohort.positive_label,
        list(ARMS),
        cohort.out_dir(f"{CLEAN_STEP}/{seed}"),
        f"G1 new_dataset PD + controls, master seed {seed}",
        design={**DESIGN, "master_seed": seed},
    )


def attempt(job, out: Path, label: str) -> None:
    """Run one (cohort, seed) pair, recording a genuine failure instead of ending the study.

    Addendum G fixes the seed list in advance and forbids dropping any of it, "including a seed
    that fails to converge or produces a degenerate fold -- such a case is reported as itself".
    So a run that raises leaves a `failure.json` beside where its summary would have gone, and
    `g2_split_noise_report.py` counts it.

    An `AssertionError` is not that case: it is the plumbing guard in `cohort_seed`, which means
    the split file and the metadata disagree about who the participants are. That would silently
    empty every training fold, so it stops the study instead of being logged as a seed effect.
    """

    try:
        job()
    except AssertionError:
        raise
    except Exception as exc:  # noqa: BLE001 - recorded verbatim, by the addendum's rule 5
        out.mkdir(parents=True, exist_ok=True)
        save_json({"failed": True, "error": f"{type(exc).__name__}: {exc}"}, out / "failure.json")
        print(f"  !! {label} failed and was recorded, not dropped: "
              f"{type(exc).__name__}: {exc}", flush=True)


def main() -> None:
    requested = sys.argv[1:]
    cohorts = [c for c in resolve_cohorts(requested) if c.clinical]
    do_clean = not requested or "parkinsonhw" in requested

    started = time.perf_counter()
    total = len(SEEDS) * (len(cohorts) + (1 if do_clean else 0))
    done = 0
    print(f"Addendum G: {len(SEEDS)} seeds x {len(cohorts)} cohorts"
          f"{' + the clean ParkinsonHW sub-cohort' if do_clean else ''} = {total} runs", flush=True)

    # Seed-major order, so that an interrupted study still covers every cohort at the seeds it
    # reached rather than every seed of the first cohort only.
    for seed in SEEDS:
        for cohort in cohorts:
            attempt(lambda: cohort_seed(cohort, seed), cohort.step_dir(f"{STEP}/{seed}"),
                    f"{cohort.name} @ {seed}")
            done += 1
            print(f"[{done}/{total}] {cohort.name} @ {seed}, "
                  f"{(time.perf_counter() - started) / 60:.1f} min elapsed", flush=True)
        if do_clean:
            attempt(lambda: parkinsonhw_clean_seed(seed),
                    COHORTS["parkinsonhw"].step_dir(f"{CLEAN_STEP}/{seed}"),
                    f"parkinsonhw-clean @ {seed}")
            done += 1
            print(f"[{done}/{total}] parkinsonhw-clean @ {seed}, "
                  f"{(time.perf_counter() - started) / 60:.1f} min elapsed", flush=True)

    print(f"\nAddendum G complete: {total} runs in "
          f"{(time.perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
