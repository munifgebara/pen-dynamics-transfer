"""Addendum I — the task-level layer.

Addendum H estimated the statement that spans the cohorts and hit an arithmetic ceiling: six
cohorts, two of them on one side of the declared moderator, smallest attainable permutation
*p* of 1/15. The claim that analysis tests is about a **task property**, and the task is a unit
this study already has in its prediction files. This step makes the task the unit: thirty slots
over six cohorts, fifteen on each side of the property.

It also does the one thing no layer of this study has done — it tests **equivalence** rather than
reading it off a null result. Every "inside the +-0.03 band" sentence in ``RESULTS.md`` is an
absence of evidence; with a margin fixed in advance and two one-sided tests it becomes a claim
that can fail.

**Nothing is rendered, no feature is recomputed, no model is fitted, no split is drawn and no arm
is re-picked.** Every number is a re-slice of ``task_predictions.csv.gz`` from the addendum F runs,
through the study's own machinery in ``stats.py`` and the same estimators as ``m1_across_cohorts``,
with the bootstrap and randomisation seeds of PROTOCOL-common section 7.

The estimand, the thirty fixed rows, the margin delta = 0.03 with its three outcomes, H14/H15 on
the moderator with its restricted within-cohort permutation, H16/H17 on equivalence, the three
sensitivity analyses, the stop rule and the limitations are registered in
``protocols/PROTOCOL-common.md``, addendum I, committed before this script existed.

    .venv/Scripts/python scripts/m2_task_level.py
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import BOOTSTRAP, RANDOMIZATION_SEED, RUNS, save_json  # noqa: E402
from m1_across_cohorts import MDE_FACTOR, pool, reml_tau2  # noqa: E402
from stats import (  # noqa: E402
    endpoint,
    holm,
    indicator_tensor,
    majority_fusion,
    prepare,
    stratified_weights,
)

OUT = RUNS / "task_level"

#: Same two descriptors, same primary, same reason as addendum H: LPQ is the descriptor the whole
#: screening-and-confirmation chain ran under and the only one where the mechanism controls locate
#: the effect. The backbone is the secondary estimand and is reported beside it.
DESCRIPTORS = {"lpq": ("lpq_selected", "lpq_static"),
               "resnet18": ("resnet18_selected", "resnet18_static")}
PRIMARY = "lpq"

#: The equivalence margin, declared in addendum I and not derived here. It is the band this
#: project has used since the PaHaW work to mean "within split noise", and addendum G measured the
#: per-cohort split half-widths (0.0021 to 0.0556) that justify it. One value for all thirty slots,
#: because a per-slot margin taken from that slot's own noise would make the threshold depend on
#: the data.
DELTA = 0.03

#: Two one-sided tests at alpha = 0.05 are the 90 % interval.
TOST_LOW, TOST_HIGH = 5.0, 95.0

#: A slot with fewer than this many participants is reported and excluded from every pooled
#: quantity. Declared in advance; on the counts in runs/ the smallest slot has 47.
MIN_UNITS = 20

#: Monte Carlo size for the unrestricted permutation, which cannot be enumerated: C(30,15) is
#: 155,117,520. The restricted one is enumerated exactly.
UNRESTRICTED_DRAWS = 100_000


@dataclass(frozen=True)
class Cohort:
    """One of the six cohorts of addendum I, with its fixed slot inventory."""

    key: str
    title: str
    #: Where the addendum F run for this cohort lives.
    step: Path
    #: slot id -> human-readable task name, exactly the cohort protocol's own table.
    slots: dict[int, str]
    #: The slot ids whose target figure is imposed by the task. The complement is
    #: shape-informative. Fixed in addendum I before any per-slot number existed.
    imposed: frozenset[int]


#: Fixed here as addendum I fixes them. ParkinsonHW is the clean sub-cohort, as in addendum H.
#: SVC2004 has no participant endpoint and is excluded by construction; the DiaGraMo three-way
#: split, the ParkinsonHW full release and the Character Trajectories 20-class addendum are not
#: admitted as extra rows.
COHORTS = (
    Cohort("pahaw", "PaHaW", RUNS / "pahaw" / "f1_within_descriptor",
           {1: "spiral", 2: "letter l", 3: "bigram le", 4: "trigram les", 5: "word lektorka",
            6: "word porovnat", 7: "word nepopadnout", 8: "sentence"},
           frozenset({1})),
    Cohort("parkinsonhw_clean", "ParkinsonHW, clean sub-cohort",
           RUNS / "parkinsonhw" / "f1_within_descriptor_clean",
           {1: "static spiral", 2: "dynamic spiral"},
           frozenset({1, 2})),
    Cohort("zhu", "Zhu et al.", RUNS / "zhu" / "f1_within_descriptor",
           {1: "spiral", 2: "wave"},
           frozenset({1, 2})),
    Cohort("diagramo", "DiaGraMo", RUNS / "diagramo" / "f1_within_descriptor",
           {1: "RCFT recognition", 2: "RCFT recall", 3: "dictation", 4: "big spiral, fast",
            5: "small spiral, fast", 6: "saw, fast", 7: "upper loops, fast",
            8: "lower loops, fast", 9: "rainbow, fast", 10: "combined loops, fast",
            11: "small spiral, precise", 12: "lower loops, precise",
            13: "combined loops, precise", 14: "copy"},
           frozenset(range(4, 14))),
    Cohort("drotar", "Drotar-Dobes", RUNS / "drotar" / "f1_within_descriptor",
           {1: "whole recording, unsegmented"},
           frozenset()),
    Cohort("chartraj", "Character Trajectories", RUNS / "chartraj" / "f1_within_descriptor",
           {1: "u vs v", 2: "o vs a", 3: "m vs n"},
           frozenset()),
)

INPUTS: list[Path] = []


def _read(path: Path, **kwargs) -> pd.DataFrame:
    INPUTS.append(path)
    return pd.read_csv(path, **kwargs)


def task_frame(cohort: Cohort) -> pd.DataFrame:
    """The task-level predictions of a cohort's addendum F run.

    ``subject_id`` is read as text on purpose: PaHaW's identifiers are zero-padded, and inferring
    ``int64`` for them is the silent bug addendum G recorded.
    """

    return _read(cohort.step / "task_predictions.csv.gz", dtype={"subject_id": str})


def slot_margin(frame: pd.DataFrame, selected: str, static: str) -> dict:
    """One slot's within-descriptor margin, with the intervals the two outcomes need.

    The contrast is ``selected - static`` so a positive number is a gain. Uncertainty is the
    study's own: 10,000 label-stratified participant bootstrap resamples for the intervals,
    participant-wise swap randomisation for the *p*, every repeat of a participant moving
    together. The 95 % interval is reported for continuity with every other table in the study;
    the **90 %** interval is the one the two one-sided tests read.
    """

    participants, labels, cells = prepare(frame)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])
    left, right = frame[frame.arm == selected], frame[frame.arm == static]
    ta, tb = (indicator_tensor(f, participants, cells) for f in (left, right))
    observed = float(endpoint(ta) - endpoint(tb))
    replicates = endpoint(ta, weights) - endpoint(tb, weights)

    rng = np.random.default_rng(RANDOMIZATION_SEED)
    swap = rng.integers(0, 2, size=(BOOTSTRAP["resamples"], len(participants))).astype(np.float64)
    from stats import macro_f1_from_counts

    count_a = np.einsum("bp,pck->bck", 1 - swap, ta) + np.einsum("bp,pck->bck", swap, tb)
    count_b = np.einsum("bp,pck->bck", swap, ta) + np.einsum("bp,pck->bck", 1 - swap, tb)
    null = macro_f1_from_counts(count_a).mean(axis=1) - macro_f1_from_counts(count_b).mean(axis=1)
    p_value = float((np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12) + 1)
                    / (BOOTSTRAP["resamples"] + 1))

    se = float(np.std(replicates, ddof=1))
    return {
        "n_units": len(participants),
        "n_positive": int(np.count_nonzero(labels == 1)),
        "score_selected": float(endpoint(ta)),
        "score_static": float(endpoint(tb)),
        "delta": observed,
        "se": se,
        "ci95_low": float(np.percentile(replicates, 2.5)),
        "ci95_high": float(np.percentile(replicates, 97.5)),
        "ci90_low": float(np.percentile(replicates, TOST_LOW)),
        "ci90_high": float(np.percentile(replicates, TOST_HIGH)),
        "p_value": p_value,
        "mde80": MDE_FACTOR * se,
    }


def outcome(row: dict) -> str:
    """The four declared outcomes, read off the 90 % interval and the fixed margin."""

    low, high = row["ci90_low"], row["ci90_high"]
    if low > DELTA:
        return "superior"
    if high < -DELTA:
        return "inferior"
    if low > -DELTA and high < DELTA:
        return "equivalent"
    return "inconclusive"


def regression_control(cohort: Cohort, frame: pd.DataFrame, descriptor: str) -> float:
    """The stop rule's control: re-derive the participant-level Delta_w and match addendum F.

    The participant frame is rebuilt from the same task predictions with the pipeline's own
    fusion rule, so a divergence past the archived rounding is a bug in this re-analysis and not
    a finding.
    """

    selected, static = DESCRIPTORS[descriptor]
    fused = majority_fusion(frame, ["arm"])
    participants, _, cells = prepare(fused)
    ta = indicator_tensor(fused[fused.arm == selected], participants, cells)
    tb = indicator_tensor(fused[fused.arm == static], participants, cells)
    measured = float(endpoint(ta) - endpoint(tb))
    path = cohort.step / "decomposition.json"
    INPUTS.append(path)
    archived = json.loads(path.read_text(encoding="utf-8"))[f"within_{descriptor}"]
    gap = abs(measured - archived)
    flag = "" if gap <= 5e-4 else "   <-- DIVERGES, this is a bug not a finding"
    print(f"    {cohort.key:>18} {descriptor:>9}: measured {measured:+.4f}  "
          f"archived {archived:+.4f}  gap {gap:.5f}{flag}")
    return gap


# --- the two-level model --------------------------------------------------------------------


def dummies(cohort_keys: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Cohort fixed effects, one column per cohort and no intercept."""

    levels = sorted(set(cohort_keys.tolist()))
    return np.column_stack([(cohort_keys == level).astype(float) for level in levels]), levels


def variance_components(table: pd.DataFrame) -> pd.DataFrame:
    """Between cohorts and between slots within a cohort, both by the addendum H estimator.

    ``reml_tau2`` with an intercept gives the total heterogeneity of the thirty slots; the same
    estimator with cohort fixed effects gives what is left **inside** cohorts, because the dummies
    absorb every between-cohort difference. The between-cohort component is the difference, floored
    at zero, which is the usual moment identity and is reported as such rather than as a separate
    REML fit.
    """

    y, v = table.delta.to_numpy(), table.se.to_numpy() ** 2
    design, _ = dummies(table.cohort.to_numpy())
    tau2_total, _ = reml_tau2(y, v)
    tau2_within, _ = reml_tau2(y, v, design)
    tau2_between = max(0.0, tau2_total - tau2_within)
    return pd.DataFrame([
        {"component": "total (thirty slots, intercept only)", "tau": float(np.sqrt(tau2_total)),
         "tau2": tau2_total, "n_levels": len(table)},
        {"component": "slots within a cohort", "tau": float(np.sqrt(tau2_within)),
         "tau2": tau2_within, "n_levels": len(table)},
        {"component": "between cohorts (total minus within)", "tau": float(np.sqrt(tau2_between)),
         "tau2": tau2_between, "n_levels": table.cohort.nunique()},
        {"component": "median sampling sd of a slot", "tau": float(np.median(table.se)),
         "tau2": float(np.median(v)), "n_levels": len(table)},
    ])


def weighted_coefficient(y: np.ndarray, w: np.ndarray, design: np.ndarray) -> float:
    """Weighted least squares coefficient of the last design column, at fixed weights."""

    xtwx = design.T @ (design * w[:, None])
    beta = np.linalg.solve(xtwx, design.T @ (y * w))
    return float(beta[-1])


def moderator(table: pd.DataFrame) -> dict:
    """H14: the task property, estimated **within** cohorts and permuted within them.

    The design is cohort fixed effects plus the binary property, so the coefficient is a
    within-cohort contrast and every between-cohort difference is absorbed by a dummy. The
    permutation holds each cohort's number of imposed slots fixed and re-labels only inside
    cohorts, which is what makes the statistic unable to borrow from between-cohort variation.
    Only PaHaW (1 of 8) and DiaGraMo (10 of 14) vary under it, so the enumeration is exactly
    C(8,1) x C(14,10) = 8,008 assignments.

    The weights are fixed at the observed model's ``1/(v + tau2_residual)``. That is an
    implementation choice and is recorded as one: refitting REML inside 8,008 enumerations would
    change the statistic between permutations as well as the labelling, and the fixed-weight
    version is the standard permutation of a meta-regression coefficient.

    The unrestricted permutation over all thirty slots is Monte Carlo, reported beside the exact
    one and never in place of it: it ignores the clustering and answers a different question.
    """

    y, v = table.delta.to_numpy(), table.se.to_numpy() ** 2
    imposed = table.imposed.to_numpy().astype(float)
    cohort_keys = table.cohort.to_numpy()
    design_cohort, levels = dummies(cohort_keys)

    design = np.column_stack([design_cohort, imposed])
    tau2_residual, beta = reml_tau2(y, v, design)
    weights = 1.0 / (v + tau2_residual)
    observed = float(beta[-1])

    # Exact restricted enumeration: choose which slots of each cohort carry the label, keeping
    # that cohort's count fixed.
    per_cohort = []
    for level in levels:
        index = np.flatnonzero(cohort_keys == level)
        size = int(imposed[index].sum())
        per_cohort.append([tuple(index[list(members)])
                           for members in combinations(range(len(index)), size)])
    enumerated = list(product(*per_cohort))

    null = np.empty(len(enumerated))
    for i, choice in enumerate(enumerated):
        mask = np.zeros(len(y))
        for part in choice:
            mask[list(part)] = 1.0
        null[i] = weighted_coefficient(y, weights, np.column_stack([design_cohort, mask]))
    extreme = int(np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12))

    # Unrestricted, for contrast only: intercept plus the property, labels shuffled over all
    # thirty slots, which mixes the between-cohort differences back in.
    design_flat = np.column_stack([np.ones(len(y)), imposed])
    tau2_flat, beta_flat = reml_tau2(y, v, design_flat)
    weights_flat = 1.0 / (v + tau2_flat)
    observed_flat = float(beta_flat[-1])
    rng = np.random.default_rng(RANDOMIZATION_SEED)
    null_flat = np.empty(UNRESTRICTED_DRAWS)
    for i in range(UNRESTRICTED_DRAWS):
        mask = rng.permutation(imposed)
        null_flat[i] = weighted_coefficient(y, weights_flat,
                                            np.column_stack([np.ones(len(y)), mask]))
    extreme_flat = int(np.count_nonzero(np.abs(null_flat) >= abs(observed_flat) - 1e-12))

    tau2_unconditional, _ = reml_tau2(y, v)
    tau2_cohort_only, _ = reml_tau2(y, v, design_cohort)
    return {
        "coefficient_within_cohort": observed,
        "tau_residual": float(np.sqrt(tau2_residual)),
        "tau_cohort_fixed_effects_only": float(np.sqrt(tau2_cohort_only)),
        "tau_unconditional": float(np.sqrt(tau2_unconditional)),
        "restricted": {
            "permutations": len(enumerated),
            "at_least_as_extreme": extreme,
            "p_exact": extreme / len(enumerated),
            "p_attainable_minimum": 1.0 / len(enumerated),
            "is_most_extreme": extreme == 1,
            "null_max": float(np.max(np.abs(null))),
            "null_sd": float(np.std(null, ddof=1)),
        },
        "unrestricted_monte_carlo": {
            "coefficient": observed_flat,
            "draws": UNRESTRICTED_DRAWS,
            "at_least_as_extreme": extreme_flat,
            "p_value": (extreme_flat + 1) / (UNRESTRICTED_DRAWS + 1),
            "null_max": float(np.max(np.abs(null_flat))),
        },
        "h14_coefficient_threshold": 0.05,
        "h14_p_threshold": 0.05,
        "verdict": ("H14 holds" if observed >= 0.05 and extreme / len(enumerated) <= 0.05
                    else "H15 holds"),
    }


def equivalence_summary(table: pd.DataFrame) -> dict:
    """H16: how many shape-informative slots are *demonstrably* as good as the bare trace."""

    informative = table[~table.imposed]
    imposed = table[table.imposed]
    counts = {side: dict(frame.outcome.value_counts()) for side, frame in
              (("informative", informative), ("imposed", imposed))}
    equivalent = int((informative.outcome == "equivalent").sum())
    return {
        "n_informative": int(len(informative)),
        "n_imposed": int(len(imposed)),
        "equivalent_informative": equivalent,
        "h16_threshold": 8,
        "verdict": "H16 holds" if equivalent >= 8 else "H17 holds",
        "superior_imposed": int((imposed.outcome == "superior").sum()),
        "counts": counts,
    }


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== regression control: the participant-level margin must reproduce addendum F")
    frames = {cohort.key: task_frame(cohort) for cohort in COHORTS}
    worst_gap = 0.0
    for cohort in COHORTS:
        for descriptor in DESCRIPTORS:
            worst_gap = max(worst_gap, regression_control(cohort, frames[cohort.key], descriptor))

    print("\n=== the thirty slots")
    rows = []
    for cohort in COHORTS:
        frame = frames[cohort.key]
        available = sorted(frame.task_id.unique())
        assert set(available) == set(cohort.slots), (
            f"{cohort.key}: runs hold slots {available}, addendum I fixed {sorted(cohort.slots)}")
        for slot in available:
            sliced = frame[frame.task_id == slot]
            row = {"cohort": cohort.key, "title": cohort.title, "slot": int(slot),
                   "task": cohort.slots[int(slot)], "imposed": int(slot) in cohort.imposed}
            for descriptor in DESCRIPTORS:
                selected, static = DESCRIPTORS[descriptor]
                result = slot_margin(sliced, selected, static)
                if descriptor == PRIMARY:
                    row.update(result)
                    row["outcome"] = outcome(result)
                else:
                    row[f"{descriptor}_outcome"] = outcome(result)
                    row.update({f"{descriptor}_{k}": v for k, v in result.items()})
            rows.append(row)

    table = pd.DataFrame(rows)
    table["p_holm_thirty"] = holm(table.p_value.tolist())
    kept = table[table.n_units >= MIN_UNITS]
    print(table[["cohort", "slot", "task", "imposed", "n_units", "score_static",
                 "score_selected", "delta", "ci90_low", "ci90_high", "outcome",
                 "mde80"]].round(4).to_string(index=False))
    if len(kept) < len(table):
        print(f"\n  {len(table) - len(kept)} slot(s) below the declared {MIN_UNITS}-unit floor "
              "and excluded from pooling")

    print("\n=== pooled over slots, and the pre-declared sensitivity sets")
    pooled = []
    sets = {
        "lpq: all thirty": kept,
        "lpq: without PaHaW": kept[kept.cohort != "pahaw"],
        "lpq: without the cohort whose floor exceeds its best real arm": kept[kept.cohort != "drotar"],
        "lpq: figure imposed": kept[kept.imposed],
        "lpq: shape informative": kept[~kept.imposed],
    }
    for label, frame in sets.items():
        pooled.append(pool(frame.delta.to_numpy(), frame.se.to_numpy() ** 2, label))
    backbone = kept.rename(columns={"resnet18_delta": "delta_b", "resnet18_se": "se_b"})
    pooled.append(pool(backbone.delta_b.to_numpy(), backbone.se_b.to_numpy() ** 2,
                       "resnet18: all thirty"))
    pooled_table = pd.DataFrame(pooled)
    print(pooled_table[["set", "k", "pooled", "ci_low", "ci_high", "tau", "i_squared", "q_p",
                        "pi_low", "pi_high"]].round(4).to_string(index=False))

    print("\n=== H14: the task property, within cohorts")
    moderator_result = moderator(kept)
    print(f"  coefficient (within cohort)      {moderator_result['coefficient_within_cohort']:+.4f}"
          f"   threshold +0.0500")
    restricted = moderator_result["restricted"]
    print(f"  restricted permutation           p = {restricted['p_exact']:.5f} "
          f"of {restricted['permutations']} assignments "
          f"(attainable minimum {restricted['p_attainable_minimum']:.5f})")
    flat = moderator_result["unrestricted_monte_carlo"]
    print(f"  unrestricted, for contrast only  coefficient {flat['coefficient']:+.4f}, "
          f"p = {flat['p_value']:.5f} of {flat['draws']} draws")
    print(f"  tau: unconditional {moderator_result['tau_unconditional']:.4f} -> "
          f"cohort effects {moderator_result['tau_cohort_fixed_effects_only']:.4f} -> "
          f"plus property {moderator_result['tau_residual']:.4f}")
    print(f"  --> {moderator_result['verdict']}")

    print("\n=== H16: equivalence on the shape-informative slots")
    equivalence = equivalence_summary(kept)
    for side in ("imposed", "informative"):
        print(f"  {side:>12}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(equivalence["counts"][side].items())))
    print(f"  equivalent among the {equivalence['n_informative']} informative slots: "
          f"{equivalence['equivalent_informative']}, threshold {equivalence['h16_threshold']}")
    print(f"  --> {equivalence['verdict']}")

    print("\n=== variance components of the slot-level margin")
    components = variance_components(kept)
    components.to_csv(OUT / "variance_components.csv", index=False)
    print(components.round(4).to_string(index=False))

    table.to_csv(OUT / "per_slot.csv", index=False)
    pooled_table.to_csv(OUT / "pooled.csv", index=False)
    save_json(moderator_result, OUT / "moderator.json")
    save_json(equivalence, OUT / "equivalence.json")
    save_json(
        {
            "addendum": "I",
            "primary_descriptor": PRIMARY,
            "delta": DELTA,
            "tost_interval": [TOST_LOW, TOST_HIGH],
            "min_units": MIN_UNITS,
            "cohorts": [cohort.key for cohort in COHORTS],
            "slots": int(len(table)),
            "imposed": int(table.imposed.sum()),
            "seeds": {"bootstrap": BOOTSTRAP, "randomization": RANDOMIZATION_SEED},
            "mde_factor": MDE_FACTOR,
            "unrestricted_draws": UNRESTRICTED_DRAWS,
            "regression_control_worst_gap": worst_gap,
            "inputs": {
                str(path.relative_to(RUNS.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(set(INPUTS)) if path.exists()
            },
            "seconds": round(time.perf_counter() - started, 1),
        },
        OUT / "manifest.json",
    )
    print(f"\nwrote {OUT} in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
