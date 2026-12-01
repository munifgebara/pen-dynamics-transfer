"""Addendum M — the decomposition on twenty seeds instead of one.

The paper's positive claim is the within-descriptor margin under LPQ (+0.086 on the clean
ParkinsonHW sub-cohort, +0.109 on Zhu) and its central negative claim is addendum F's H9, that the
within-backbone margin is inside ±0.03. Both were measured on one draw of the confirmation
partition, while this project's rule 3 says no gain counts without repetition under fresh seeds.
This step applies the rule to those two numbers.

**M1** reads a quantity that already exists. Addendum G built twenty fresh master seeds for every
cohort and ran ``lpq_static`` and ``lpq_selected`` under each, so Δ_w(LPQ) is already computed on
twenty partitions; ``g2_split_noise_report.py`` reduced each cohort to its own reported arm instead,
which for four of seven rows is the across-descriptor Δ. Nothing is run here, only read. The
addendum says plainly that this is pre-registration of an analysis and not of an experiment.

**M2** is the run: ``resnet18_static``, the one arm addendum G omitted, on those same twenty seed
partitions. Pairing it with addendum G's ``resnet18_selected`` from the same seed gives Δ_w(ResNet18)
twenty times instead of once. Nothing is rendered, no feature is extracted, no descriptor is
introduced and no partition is built.

``lpq_static`` is run beside it although addendum G already has it, and that is deliberate: it costs
little, and if this step's ``lpq_static`` disagrees with addendum G's under the same seed then the
pairing of two different runs is unsound and every M2 number is void. :func:`consistency` asserts it
rather than trusting it.

Execution is **seed-major**, so a run stopped by the 08:00 rule leaves every cohort with the same
number of completed seeds. Below ``MINIMUM_SEEDS`` nothing is reported for any cohort.

H22 to H25, the order of execution, the five-seed minimum and the stop rule are registered in
``protocols/PROTOCOL-common.md``, addendum M, committed before this file was written.

    .venv/Scripts/python scripts/s1_seed_decomposition.py read
    .venv/Scripts/python scripts/s1_seed_decomposition.py run [seed ...]
    .venv/Scripts/python scripts/s1_seed_decomposition.py report
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a1_parkinsonhw_source import SOURCE_POSITIVE, annotated_metadata, evaluate  # noqa: E402
from common import (  # noqa: E402
    CONFIRMATION,
    COHORTS,
    RUNS,
    VALIDATION,
    Cohort,
    load_json,
    save_json,
)
from h5_competitive import run as competitive_run  # noqa: E402

#: Addendum G's seed list, verbatim. Not re-derived and not extended: the partitions these name
#: already exist on disk, and a seed outside this tuple has no partition to pair with.
SEEDS = tuple(range(20270101, 20270121))

#: Addendum G's design, which built those partitions.
DESIGN = {"repeats": 5, "outer_folds": 5, "inner_folds": 3}

#: The two arms M2 runs. ``resnet18_static`` is the one addendum G omitted; ``lpq_static`` is the
#: consistency check described in the module docstring, and it also gives the contrast machinery a
#: pair, which a single-arm run would not.
ARMS = ("lpq_static", "resnet18_static")

#: Where addendum G's runs are, and where M2's go. M2 never writes into addendum G's directories.
G_STEP = "g1_split_noise"
G_CLEAN_STEP = "g1_split_noise_clean"
STEP = "m2_backbone_static"
CLEAN_STEP = "m2_backbone_static_clean"

#: The six cohorts addendum M names, plus the clean sub-cohort, which is the variant the paper
#: reports for ParkinsonHW and therefore the one the decomposition is about.
COHORT_NAMES = ("zhu", "drotar", "parkinsonhw", "pahaw", "diagramo", "chartraj")
CLEAN_KEY = "parkinsonhw-clean"

#: Addendum M: below five completed seeds, no number is reported for any cohort.
MINIMUM_SEEDS = 5

#: The declared band. A margin inside it is "inside split noise" in the sense addendum G measured.
RULE = 0.03

#: Addendum F's confirmation-partition values, so the table can print the single draw beside the
#: twenty. Transcribed from the addendum F result table in the protocol, not recomputed here.
CONFIRMATION_DRAW = {
    CLEAN_KEY: {"lpq": 0.086, "resnet18": 0.014},
    "zhu": {"lpq": 0.109, "resnet18": -0.014},
    "diagramo": {"lpq": -0.021, "resnet18": -0.011},
    "drotar": {"lpq": 0.010, "resnet18": -0.063},
    "pahaw": {"lpq": 0.002, "resnet18": 0.011},
    "chartraj": {"lpq": 0.008, "resnet18": 0.001},
}


def declared_splits(cohort: Cohort, seed: int) -> str:
    """Refuse any partition addendum M did not declare, before a worker ever loads it.

    Addendum M runs on addendum G's seed files and on nothing else. The confirmation partition is
    the one this project protects most, so it is named and refused explicitly rather than merely
    not being requested; the screening partition is refused too, because pairing an M2 run against
    addendum G's ``resnet18_selected`` is only valid under the identical partition.
    """

    # The registered-layer seeds are tested first, and deliberately: they would also fail the
    # declared-list test below, but a refusal that names the real reason is the one worth having,
    # and a check placed after a broader one is a check that never runs.
    if seed in (CONFIRMATION["master_seed"], VALIDATION["master_seed"]):
        raise SystemExit(f"seed {seed} is a registered-layer master seed and is refused here")
    if seed not in SEEDS:
        raise SystemExit(f"seed {seed} is not in addendum M's declared list")

    name = f"g1_{seed}"
    path = cohort.out_dir("splits") / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"{cohort.name}: addendum G's partition {name}.json is absent")

    splits = load_json(path)
    found = splits.get("master_seed")
    if found != seed:
        raise SystemExit(f"{path} says master seed {found}, not the {seed} its name claims")
    return name


def scores(path: Path) -> dict[str, float] | None:
    """Participant macro F1 per arm from one run directory, or None if it has not run."""

    summary = path / "summary.csv"
    if not summary.exists():
        return None
    frame = pd.read_csv(summary)
    return dict(zip(frame.arm, frame.participant_macro_f1.astype(float), strict=True))


def g_scores(key: str, seed: int) -> dict[str, float] | None:
    """Addendum G's run for one cohort and seed."""

    if key == CLEAN_KEY:
        return scores(COHORTS["parkinsonhw"].step_dir(f"{G_CLEAN_STEP}/{seed}"))
    return scores(COHORTS[key].step_dir(f"{G_STEP}/{seed}"))


def m_scores(key: str, seed: int) -> dict[str, float] | None:
    """M2's run for one cohort and seed."""

    if key == CLEAN_KEY:
        return scores(COHORTS["parkinsonhw"].step_dir(f"{CLEAN_STEP}/{seed}"))
    return scores(COHORTS[key].step_dir(f"{STEP}/{seed}"))


def keys() -> tuple[str, ...]:
    """Every cohort of addendum M, with the clean sub-cohort in ParkinsonHW's place in the order."""

    return COHORT_NAMES + (CLEAN_KEY,)


def consistency(key: str, seed: int, g: dict[str, float], m: dict[str, float]) -> float:
    """The check that makes pairing two runs legitimate, as an assertion and not a hope.

    M2 and addendum G ran ``lpq_static`` on the same participants under the same partition file and
    the same design. The two numbers must agree. If they do not, the two runs are not comparable and
    Δ_w(ResNet18) built across them means nothing, so this stops the study rather than being noted.
    """

    gap = abs(g["lpq_static"] - m["lpq_static"])
    if gap > 1e-6:
        raise AssertionError(
            f"{key} @ {seed}: lpq_static is {g['lpq_static']:.6f} in addendum G and "
            f"{m['lpq_static']:.6f} here, a gap of {gap:.2e} under the same partition -- "
            "the two runs are not comparable and no M2 number may be paired across them"
        )
    return gap


def run_seed(seed: int) -> None:
    """One seed across every cohort. Seed-major, so truncation is balanced by construction."""

    for name in COHORT_NAMES:
        cohort = COHORTS[name]
        out = cohort.step_dir(f"{STEP}/{seed}")
        if (out / "summary.csv").exists():
            print(f"  {name} @ {seed}: already done, skipping", flush=True)
            continue
        splits = declared_splits(cohort, seed)
        competitive_run(cohort, splits, f"{STEP}/{seed}", ARMS)

    clean = COHORTS["parkinsonhw"]
    out = clean.step_dir(f"{CLEAN_STEP}/{seed}")
    if (out / "summary.csv").exists():
        print(f"  {CLEAN_KEY} @ {seed}: already done, skipping", flush=True)
        return

    # The clean sub-cohort builds its partition from the design rather than from a file, exactly as
    # addendum G's `parkinsonhw_clean_seed` did, so the two are the same partition for the same seed.
    metadata = annotated_metadata()
    rows = np.flatnonzero(
        (metadata.source_dir.to_numpy() == SOURCE_POSITIVE)
        | (metadata.label.to_numpy() == clean.negative_label)
    )
    evaluate(
        metadata,
        rows,
        "label",
        clean.positive_label,
        list(ARMS),
        clean.out_dir(f"{CLEAN_STEP}/{seed}"),
        f"M2 new_dataset PD + controls, backbone bare trace, master seed {seed}",
        design={**DESIGN, "master_seed": seed},
    )


def margins() -> pd.DataFrame:
    """Every margin available, one row per cohort and seed, with its source named.

    ``within_lpq`` comes from addendum G alone, so it is present for every completed G seed. It is
    M1. ``within_resnet18`` needs M2's ``resnet18_static`` beside addendum G's
    ``resnet18_selected``, so it appears only where M2 has run. It is M2.
    """

    rows = []
    for key in keys():
        for seed in SEEDS:
            g = g_scores(key, seed)
            if g is None or "lpq_selected" not in g or "lpq_static" not in g:
                continue
            row = {
                "cohort": key,
                "seed": seed,
                "within_lpq": g["lpq_selected"] - g["lpq_static"],
                "within_resnet18": np.nan,
                "lpq_static_gap": np.nan,
            }
            m = m_scores(key, seed)
            if m is not None and "resnet18_static" in m and "resnet18_selected" in g:
                row["lpq_static_gap"] = consistency(key, seed, g, m)
                row["within_resnet18"] = g["resnet18_selected"] - m["resnet18_static"]
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per cohort: the seed interval of each margin, beside addendum F's single draw."""

    rows = []
    for key in keys():
        part = frame[frame.cohort == key]
        if part.empty:
            continue
        row = {"cohort": key, "g_seeds": len(part)}
        for label, column in (("lpq", "within_lpq"), ("resnet18", "within_resnet18")):
            values = part[column].dropna().to_numpy()
            row[f"{label}_seeds"] = len(values)
            row[f"{label}_confirmation"] = CONFIRMATION_DRAW.get(key, {}).get(label, np.nan)
            if len(values) >= MINIMUM_SEEDS:
                row[f"{label}_mean"] = values.mean()
                row[f"{label}_sd"] = values.std(ddof=1)
                row[f"{label}_p05"] = np.percentile(values, 5)
                row[f"{label}_p95"] = np.percentile(values, 95)
            else:
                # Addendum M: below five seeds nothing is reported, for any cohort.
                for suffix in ("mean", "sd", "p05", "p95"):
                    row[f"{label}_{suffix}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


#: The cohorts H22 named as expected nulls. The full ParkinsonHW release is in neither list: the
#: paper reports the clean sub-cohort, so H22 named that one and left the release unnamed. Printing
#: it as a null would attribute to the addendum a prediction it did not make.
DECLARED_NULLS = ("drotar", "pahaw", "diagramo", "chartraj")


def verdict(table: pd.DataFrame, label: str, decisive: tuple[str, ...]) -> None:
    """Print each declared hypothesis against the measured seed means, without deciding anything."""

    column = f"{label}_mean"
    ready = table[table[column].notna()]
    if ready.empty:
        print(f"  {label}: fewer than {MINIMUM_SEEDS} seeds everywhere, nothing reported")
        return
    for row in ready.itertuples():
        mean = getattr(row, column)
        if row.cohort in decisive:
            where = "decisive"
        elif row.cohort in DECLARED_NULLS:
            where = "null"
        else:
            where = "unnamed"
        band = "above +0.03" if mean > RULE else ("below -0.03" if mean < -RULE else "inside ±0.03")
        print(
            f"  {row.cohort:<18} {where:<8} seed mean {mean:+.4f} {band:<13} "
            f"(n={int(getattr(row, f'{label}_seeds'))}, "
            f"confirmation draw {getattr(row, f'{label}_confirmation'):+.3f})"
        )


def report() -> None:
    frame = margins()
    if frame.empty:
        print("no addendum G seed runs found; nothing to read")
        return
    table = summarise(frame)

    columns = ["cohort", "lpq_seeds", "lpq_mean", "lpq_sd", "lpq_p05", "lpq_p95",
               "lpq_confirmation", "resnet18_seeds", "resnet18_mean", "resnet18_sd",
               "resnet18_p05", "resnet18_p95", "resnet18_confirmation"]
    print(table[columns].round(4).to_string(index=False))

    print("\nH22 / H23 -- within-LPQ margin, which is M1, a declared reading of existing runs:")
    verdict(table, "lpq", (CLEAN_KEY, "zhu"))
    print("\nH24 / H25 -- within-backbone margin, which is M2, F1's H9 with twenty draws:")
    verdict(table, "resnet18", ())

    gaps = frame.lpq_static_gap.dropna()
    if len(gaps):
        print(f"\nconsistency of lpq_static across the two runs: {len(gaps)} pairs, "
              f"largest gap {gaps.max():.2e}")

    frame.to_csv(RUNS / "addendum_m_seeds.csv", index=False)
    table.to_csv(RUNS / "addendum_m_table.csv", index=False)
    print(f"\nwritten to {RUNS / 'addendum_m_table.csv'} and {RUNS / 'addendum_m_seeds.csv'}")


def main() -> None:
    argv = sys.argv[1:]
    stage = argv[0] if argv else "report"

    if stage == "read":
        # M1 on its own: no run, only the quantity addendum G already computed.
        report()
        return

    if stage == "run":
        wanted = [int(value) for value in argv[1:]] or list(SEEDS)
        started = time.perf_counter()
        for index, seed in enumerate(wanted, start=1):
            print(f"\n=== addendum M2, seed {seed} ({index} of {len(wanted)})", flush=True)
            run_seed(seed)
            save_json(
                {"seeds_done": wanted[:index], "arms": list(ARMS),
                 "seconds": round(time.perf_counter() - started, 1)},
                RUNS / "addendum_m_manifest.json",
            )
        report()
        return

    report()


if __name__ == "__main__":
    main()
