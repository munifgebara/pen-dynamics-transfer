"""Addendum H — the across-cohort layer.

The study's statistics are per-cohort statistics repeated six times. Six correct per-cohort
analyses do not constitute an analysis of the statement that spans them, and the paper's claim
*is* a statement that spans them: the encoding gains where the task fixes the figure and nothing
where the produced shape carries the label. The quantity that claim is about --- how much the
effect differs between cohorts --- has never been estimated.

This step estimates it, and three things that go with it: the six margins as one Holm family, the
minimum detectable effect of each cohort, and the variance components of the margin over cohort,
master seed and repeat.

**Nothing is rendered, no feature is recomputed, no model is fitted and no split is drawn.** Every
number here is a re-analysis of prediction files already in ``runs/``, through the study's own
machinery in ``stats.py``, with the bootstrap and randomisation seeds of §7. Where a run archived
only task predictions, the participant frame is rebuilt with the pipeline's own
``majority_fusion`` and checked against the participant score that run already reported.

H10 and H11 (heterogeneity), H12 and H13 (the moderator), the fixed six rows, the pre-declared
floor sensitivity, the stop rule and the declared limitations are registered in
``protocols/PROTOCOL-common.md``, addendum H, committed before this ran.

    .venv/Scripts/python scripts/m1_across_cohorts.py
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import hashlib
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import BOOTSTRAP, RANDOMIZATION_SEED, RUNS, save_json  # noqa: E402
from stats import (  # noqa: E402
    endpoint,
    holm,
    indicator_tensor,
    majority_fusion,
    prepare,
    paired_test,
    stratified_weights,
)

OUT = RUNS / "across_cohorts"

#: The estimand is a margin against the bare trace **under the same descriptor**. LPQ is primary
#: for a reason that predates these numbers (addenda C and E): it is the descriptor the whole
#: screening-and-confirmation chain ran under, and the only one where the mechanism controls
#: locate the effect. The backbone is secondary and reported beside it.
DESCRIPTORS = {"lpq": ("lpq_selected", "lpq_static"),
               "resnet18": ("resnet18_selected", "resnet18_static")}
PRIMARY = "lpq"

#: 80 % power, two-sided 5 %: z(0.975) + z(0.80) = 2.80.
MDE_FACTOR = float(sps.norm.ppf(0.975) + sps.norm.ppf(0.80))


@dataclass(frozen=True)
class Row:
    """One of the six fixed rows of addendum H."""

    key: str
    title: str
    #: Where the addendum F run for this row lives.
    step: Path
    #: Where its twenty fresh-seed runs live (addendum G), for the variance components.
    seeds: Path
    #: Where its capture floor lives (addendum D).
    floor: Path
    #: The declared binary moderator: the task fixes the figure, or the shape carries the label.
    figure_fixed: bool


#: Fixed here, as the addendum fixes them: one row per cohort, exactly the six of the headline
#: table. The ParkinsonHW full release and the DiaGraMo task slices exist in ``runs/`` and are
#: deliberately absent --- admitting them would let the family be chosen. SVC2004 has no
#: participant endpoint and is excluded by construction.
ROWS = (
    Row("parkinsonhw_clean", "ParkinsonHW, clean sub-cohort",
        RUNS / "parkinsonhw" / "f1_within_descriptor_clean",
        RUNS / "parkinsonhw" / "g1_split_noise_clean",
        # The paper's floor for this row comes from the clean sub-cohort's own confirmation run,
        # not from `d1_capture_floor`, which is the full 76-unit release. Same source as
        # `x3_paper_tables.SOURCE`, so Delta_phi here is the Delta_phi the paper prints.
        RUNS / "parkinsonhw" / "c2_clean_confirmation", True),
    Row("zhu", "Zhu et al.",
        RUNS / "zhu" / "f1_within_descriptor", RUNS / "zhu" / "g1_split_noise",
        RUNS / "zhu" / "d1_capture_floor", True),
    Row("diagramo", "DiaGraMo, 14 slots",
        RUNS / "diagramo" / "f1_within_descriptor", RUNS / "diagramo" / "g1_split_noise",
        RUNS / "diagramo" / "d1_capture_floor", False),
    Row("drotar", "Drotar-Dobes",
        RUNS / "drotar" / "f1_within_descriptor", RUNS / "drotar" / "g1_split_noise",
        RUNS / "drotar" / "d1_capture_floor", False),
    Row("pahaw", "PaHaW",
        RUNS / "pahaw" / "f1_within_descriptor", RUNS / "pahaw" / "g1_split_noise",
        RUNS / "pahaw" / "d1_capture_floor", False),
    Row("chartraj", "Character Trajectories",
        RUNS / "chartraj" / "f1_within_descriptor", RUNS / "chartraj" / "g1_split_noise",
        RUNS / "chartraj" / "d1_capture_floor", False),
)

INPUTS: list[Path] = []


def _read(path: Path, **kwargs) -> pd.DataFrame:
    """Read a run artefact and record it for the manifest."""

    INPUTS.append(path)
    return pd.read_csv(path, **kwargs)


def participant_frame(step: Path) -> pd.DataFrame:
    """The participant-level predictions of a run.

    Most runs archive them directly. The clean ParkinsonHW sub-cohort goes through the evaluator
    of addendum C2, which saved only the task frame, so the participant frame is rebuilt with the
    pipeline's own fusion rule --- majority over the participant's available tasks, ties to the
    positive class --- and :func:`check_against_summary` then verifies that the rebuild reproduces
    the participant score that run already reported.

    ``subject_id`` is read as text on purpose: PaHaW's identifiers are zero-padded, and inferring
    ``int64`` for them is the silent bug addendum G recorded.
    """

    direct = step / "participant_predictions.csv"
    if direct.exists():
        return _read(direct, dtype={"subject_id": str})
    tasks = _read(step / "task_predictions.csv.gz", dtype={"subject_id": str})
    return majority_fusion(tasks, ["arm"])


def margin(frame: pd.DataFrame, selected: str, static: str) -> dict:
    """One cohort's within-descriptor margin, its bootstrap spread and its randomisation p.

    The contrast is ``selected - static`` so that a positive number is a gain, and it runs through
    the same :func:`paired_test` every other contrast in the study runs through: 10,000
    label-stratified participant resamples for the interval, participant-wise swap randomisation
    for the p, all repeats of a participant moving together. The standard error is the standard
    deviation of the same bootstrap replicates the interval comes from, so the pooled model below
    weights cohorts by the study's own notion of uncertainty rather than a new one.
    """

    participants, labels, cells = prepare(frame)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])
    left, right = frame[frame.arm == selected], frame[frame.arm == static]
    result = paired_test(left, right, participants, cells,
                         BOOTSTRAP["resamples"], RANDOMIZATION_SEED, weights)
    ta, tb = (indicator_tensor(f, participants, cells) for f in (left, right))
    replicates = endpoint(ta, weights) - endpoint(tb, weights)
    se = float(np.std(replicates, ddof=1))
    return {
        "n_units": len(participants),
        "score_selected": float(endpoint(ta)),
        "score_static": float(endpoint(tb)),
        "delta": result["delta"],
        "se": se,
        "ci_low": result["ci_low"],
        "ci_high": result["ci_high"],
        "p_value": result["p_value"],
        "mde80": MDE_FACTOR * se,
    }


def check_against_summary(row: Row, descriptor: str, measured: float) -> float:
    """Regression control: the re-derived margin must equal the one the run archived.

    ``decomposition.json`` of each addendum F run carries ``within_lpq`` and ``within_resnet18``
    rounded to four places. A divergence past that rounding is a bug in this re-analysis, not a
    finding, and is printed as one.
    """

    import json

    path = row.step / "decomposition.json"
    INPUTS.append(path)
    archived = json.loads(path.read_text(encoding="utf-8"))[f"within_{descriptor}"]
    gap = abs(measured - archived)
    flag = "" if gap <= 5e-4 else "   <-- DIVERGES, this is a bug not a finding"
    print(f"    {row.key:>18} {descriptor:>9}: measured {measured:+.4f}  "
          f"archived {archived:+.4f}  gap {gap:.5f}{flag}")
    return gap


# --- random-effects pooling -----------------------------------------------------------------


def reml_tau2(y: np.ndarray, v: np.ndarray, design: np.ndarray | None = None,
              iterations: int = 500, tolerance: float = 1e-14) -> tuple[float, np.ndarray]:
    """REML between-cohort variance, and the weighted coefficients that go with it.

    The fixed point is the standard one: with ``w = 1/(v + tau2)`` and ``beta`` the weighted least
    squares fit, ``tau2`` solves

        tau2 = sum w^2 [ (y - X beta)^2 + x' (X'WX)^-1 x - v ] / sum w^2,

    which for an intercept-only design reduces to the familiar form with ``1/sum w``. REML is
    fixed in the addendum rather than chosen here, because the method-of-moments estimator is
    biased downward at six studies.
    """

    k = len(y)
    X = np.ones((k, 1)) if design is None else design
    tau2 = max(0.0, float(np.var(y, ddof=1) - np.mean(v)))
    beta = np.zeros(X.shape[1])
    for _ in range(iterations):
        w = 1.0 / (v + tau2)
        xtwx_inv = np.linalg.inv(X.T @ (X * w[:, None]))
        beta = xtwx_inv @ (X.T @ (y * w))
        residual = y - X @ beta
        leverage = np.einsum("ij,jk,ik->i", X, xtwx_inv, X)
        updated = max(0.0, float(np.sum(w**2 * (residual**2 + leverage - v)) / np.sum(w**2)))
        if abs(updated - tau2) < tolerance:
            tau2 = updated
            break
        tau2 = updated
    return tau2, beta


def pool(y: np.ndarray, v: np.ndarray, label: str) -> dict:
    """Pooled margin with heterogeneity, a Hartung-Knapp interval and a prediction interval."""

    k = len(y)
    fixed_weights = 1.0 / v
    theta_fixed = float(fixed_weights @ y / fixed_weights.sum())
    q_statistic = float(np.sum(fixed_weights * (y - theta_fixed) ** 2))
    df = k - 1
    i_squared = max(0.0, (q_statistic - df) / q_statistic) * 100 if q_statistic > 0 else 0.0
    tau2, _ = reml_tau2(y, v)
    # DerSimonian-Laird beside it, reported and never substituted. The protocol fixed REML
    # because the method-of-moments estimator is biased downward at six studies; printing both is
    # how a reader sees how much of a verdict on $\hat\tau$ rests on that choice. It can only
    # weaken a verdict, never recover one, which is why the stop rule permits it.
    fixed_sum = fixed_weights.sum()
    tau2_dl = max(0.0, (q_statistic - df) / (fixed_sum - np.sum(fixed_weights**2) / fixed_sum))
    weights = 1.0 / (v + tau2)
    theta = float(weights @ y / weights.sum())
    se_classic = float(np.sqrt(1.0 / weights.sum()))
    # Hartung-Knapp: the pooled interval is scaled by how badly the cohorts fit the pooled value,
    # on k-1 degrees of freedom, which is what makes it usable at six studies.
    se_hk = float(np.sqrt(np.sum(weights * (y - theta) ** 2) / ((k - 1) * weights.sum())))
    t_hk = float(sps.t.ppf(0.975, k - 1))
    t_pi = float(sps.t.ppf(0.975, k - 2))
    spread = float(np.sqrt(tau2 + se_classic**2))
    return {
        "set": label,
        "k": k,
        "pooled": theta,
        "se_hk": se_hk,
        "ci_low": theta - t_hk * se_hk,
        "ci_high": theta + t_hk * se_hk,
        "se_classic": se_classic,
        "ci_low_classic": theta - 1.959964 * se_classic,
        "ci_high_classic": theta + 1.959964 * se_classic,
        "tau": float(np.sqrt(tau2)),
        "tau2": tau2,
        "tau_dl": float(np.sqrt(tau2_dl)),
        "i_squared": i_squared,
        "q": q_statistic,
        "q_df": df,
        "q_p": float(sps.chi2.sf(q_statistic, df)) if df > 0 else float("nan"),
        "pi_low": theta - t_pi * spread,
        "pi_high": theta + t_pi * spread,
        "fixed_effect": theta_fixed,
    }


def verdict(pooled: dict, tau_key: str = "tau") -> str:
    """H10, H11 or the band declared ambiguous between them, by the registered thresholds."""

    high = pooled[tau_key] >= 0.03 and pooled["i_squared"] >= 50.0
    low = pooled[tau_key] < 0.03 and pooled["i_squared"] < 50.0
    return "H10 holds" if high else "H11 holds" if low else "ambiguous, as declared"


# --- the moderator --------------------------------------------------------------------------


def moderator(rows: tuple[Row, ...], y: np.ndarray, v: np.ndarray) -> dict:
    """Meta-regression on the declared binary moderator, with its exact permutation test.

    The permutation re-labels cohorts over all 15 ways of placing two of the six in the
    figure-fixed group and leaves every cohort's estimate and variance untouched. With six
    cohorts the smallest attainable p is 1/15, which the addendum declared before this ran: no
    outcome of this test can be called significant, and the attainable minimum is printed beside
    the p so that it cannot be read as one.
    """

    figure = np.array([row.figure_fixed for row in rows])
    design = np.column_stack([np.ones(len(y)), figure.astype(float)])
    tau2_residual, beta = reml_tau2(y, v, design)
    _, beta_null = reml_tau2(y, v)

    def unweighted(mask: np.ndarray) -> float:
        return float(y[mask].mean() - y[~mask].mean())

    def weighted(mask: np.ndarray) -> float:
        d = np.column_stack([np.ones(len(y)), mask.astype(float)])
        return float(reml_tau2(y, v, d)[1][1])

    size = int(figure.sum())
    assignments = list(combinations(range(len(y)), size))
    rows_out = []
    for statistic_name, function in (("unweighted", unweighted), ("weighted", weighted)):
        observed = function(figure)
        null = []
        for members in assignments:
            mask = np.zeros(len(y), dtype=bool)
            mask[list(members)] = True
            null.append(function(mask))
        null = np.asarray(null)
        extreme = int(np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12))
        rows_out.append({
            "statistic": statistic_name,
            "observed": observed,
            "permutations": len(assignments),
            "at_least_as_extreme": extreme,
            "p_exact": extreme / len(assignments),
            "p_attainable_minimum": 1.0 / len(assignments),
            "is_most_extreme": extreme == 1,
            "null_max": float(np.max(np.abs(null))),
        })
    return {
        "coefficient": float(beta[1]),
        "intercept": float(beta[0]),
        "tau_residual": float(np.sqrt(tau2_residual)),
        "tau_unconditional": float(np.sqrt(reml_tau2(y, v)[0])),
        "pooled_null_model": float(beta_null[0]),
        "permutation": rows_out,
    }


# --- the floor, and the pre-declared sensitivity ---------------------------------------------


def floor_margin(row: Row, score_selected: float) -> dict:
    """Delta_phi for this row, under both readings of the addendum's exclusion rule.

    The addendum defines the third estimand as "each reported arm minus its cohort's floor" and
    the exclusion rule as removing cohorts "whose floor equals or exceeds its real arms". Those
    two sentences can be read against the primary estimand's minimap arm or against the best real
    arm of the floor run, so both are computed and both are printed. The declared sensitivity uses
    the first, because the pooled quantity is about the primary estimand; the second is reported so
    the ambiguity is visible rather than resolved silently.
    """

    summary = _read(row.floor / "summary.csv")
    scores = dict(zip(summary.arm, summary.participant_macro_f1.astype(float), strict=True))
    floor = scores["capture_artifact"]
    real = {arm: value for arm, value in scores.items()
            if arm not in {"capture_artifact", "acquisition_nuisance"}}
    return {
        "floor": floor,
        "delta_phi_primary_arm": score_selected - floor,
        "delta_phi_best_real_arm": max(real.values()) - floor,
        "best_real_arm": max(real, key=real.get),
    }


# --- variance components ---------------------------------------------------------------------


def seed_margins(row: Row) -> pd.DataFrame:
    """The primary margin on each of the twenty fresh seeds, split by repeat.

    Addendum G ran the four competitive arms under twenty fresh master seeds, which includes both
    arms of the primary estimand. It did **not** run ``resnet18_static``, so the seed-level view
    exists for the primary descriptor only; the secondary's seed variance is not available and is
    reported as absent rather than substituted.
    """

    selected, static = DESCRIPTORS[PRIMARY]
    records = []
    for directory in sorted(p for p in row.seeds.iterdir() if p.is_dir()):
        frame = participant_frame(directory)
        if not {selected, static} <= set(frame.arm.unique()):
            continue
        for repeat in sorted(frame.repeat.unique()):
            slice_ = frame[frame.repeat == repeat]
            participants, _, cells = prepare(slice_)
            values = {
                arm: float(endpoint(indicator_tensor(slice_[slice_.arm == arm], participants, cells)))
                for arm in (selected, static)
            }
            records.append({"cohort": row.key, "seed": directory.name, "repeat": int(repeat),
                            "delta": values[selected] - values[static]})
    return pd.DataFrame(records)


def variance_components(frame: pd.DataFrame) -> pd.DataFrame:
    """Decompose the margin into cohort, master seed within cohort, and repeat within seed.

    A plain nested decomposition, written out rather than fitted, so that each line is the spread
    of an explicit set of deviations: cohort means around the grand mean, seed means around their
    cohort mean, and single repeats around their seed mean.
    """

    cohort_means = frame.groupby("cohort").delta.mean()
    seed_means = frame.groupby(["cohort", "seed"]).delta.mean()
    pieces = {
        "cohort": (cohort_means - frame.delta.mean()).to_numpy(),
        "seed_within_cohort": (
            seed_means - seed_means.index.get_level_values("cohort").map(cohort_means)
        ).to_numpy(),
        "repeat_within_seed": (
            frame.delta - frame.groupby(["cohort", "seed"]).delta.transform("mean")
        ).to_numpy(),
    }
    rows = [{"component": name, "sd": float(np.std(values, ddof=1)),
             "n_levels": int(np.size(values))} for name, values in pieces.items()]
    rows.append({"component": "total", "sd": float(frame.delta.std(ddof=1)),
                 "n_levels": int(len(frame))})
    rows.append({"component": "cohort_means_unweighted_range",
                 "sd": float(cohort_means.max() - cohort_means.min()),
                 "n_levels": int(frame.cohort.nunique())})
    return pd.DataFrame(rows)


def seed_variance(frame: pd.DataFrame) -> pd.Series:
    """Per cohort, the variance of the primary margin over the twenty fresh master seeds.

    The addendum declares this as a second weighting with equal standing: the participant
    bootstrap never sees split variation, and this does, so a cohort that is stable across
    participants but unstable across splits is weighted differently under the two. The quantity is
    the spread of a single reported margin under a fresh split, which is what one draw of the
    protocol buys.
    """

    per_seed = frame.groupby(["cohort", "seed"]).delta.mean()
    return per_seed.groupby("cohort").var(ddof=1)


# --- the run ---------------------------------------------------------------------------------


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== regression control: the re-derived margins against the archived ones")
    per_cohort: dict[str, dict] = {}
    worst_gap = 0.0
    for row in ROWS:
        frame = participant_frame(row.step)
        entry: dict = {"cohort": row.key, "title": row.title, "figure_fixed": row.figure_fixed}
        for descriptor, (selected, static) in DESCRIPTORS.items():
            measured = margin(frame, selected, static)
            worst_gap = max(worst_gap, check_against_summary(row, descriptor, measured["delta"]))
            entry.update({f"{descriptor}_{key}": value for key, value in measured.items()})
        entry.update(floor_margin(row, entry[f"{PRIMARY}_score_selected"]))
        per_cohort[row.key] = entry
    print(f"\n    worst gap {worst_gap:.6f}"
          f"{'  (within archive rounding)' if worst_gap <= 5e-4 else '  (BUG)'}")

    table = pd.DataFrame([per_cohort[row.key] for row in ROWS])
    table.to_csv(OUT / "per_cohort.csv", index=False)
    INPUTS.append(OUT / "per_cohort.csv")

    print("\n=== the six rows, primary estimand (within-descriptor margin under LPQ)")
    view = table[["cohort", "figure_fixed", "lpq_n_units", "lpq_delta", "lpq_se",
                  "lpq_ci_low", "lpq_ci_high", "lpq_p_value", "lpq_mde80",
                  "floor", "delta_phi_primary_arm"]]
    print(view.round(4).to_string(index=False))

    # --- the six as one Holm family, declared in the addendum
    p_values = table[f"{PRIMARY}_p_value"].tolist()
    table["p_holm_six_cohort_family"] = holm(p_values)
    print("\n=== the six primary contrasts as one Holm family")
    print(table[["cohort", "lpq_delta", "lpq_p_value", "p_holm_six_cohort_family"]]
          .round(4).to_string(index=False))

    # --- the twenty fresh seeds, needed here because the second declared weighting uses them
    print("\n=== the twenty fresh seeds of addendum G, for the second weighting")
    seeds = pd.concat([seed_margins(row) for row in ROWS], ignore_index=True)
    seeds.to_csv(OUT / "seed_margins.csv", index=False)
    seed_var = seed_variance(seeds)
    print(f"    {len(seeds)} margins over {seeds.cohort.nunique()} cohorts, "
          f"{seeds.groupby('cohort').seed.nunique().min()}-"
          f"{seeds.groupby('cohort').seed.nunique().max()} seeds each")
    table["seed_sd"] = table.cohort.map(np.sqrt(seed_var))
    print(table[["cohort", "lpq_se", "seed_sd"]].round(4).to_string(index=False))

    # --- pooling, both descriptors, both declared weightings, and the floor sensitivity
    keep = table.delta_phi_primary_arm > 0
    dropped = table.loc[~keep, "cohort"].tolist()
    pooled_rows = []
    for descriptor in DESCRIPTORS:
        y = table[f"{descriptor}_delta"].to_numpy(dtype=float)
        v = table[f"{descriptor}_se"].to_numpy(dtype=float) ** 2
        result = pool(y, v, f"{descriptor}:all six")
        result["verdict"] = verdict(result)
        result["verdict_dl"] = verdict(result, "tau_dl")
        pooled_rows.append(result)
    # Second weighting, declared with equal standing. It exists for the primary descriptor only:
    # addendum G ran the four competitive arms, which do not include `resnet18_static`, so there
    # is no seed-level view of the secondary margin. Reported as absent, not substituted.
    y = table[f"{PRIMARY}_delta"].to_numpy(dtype=float)
    v = table.seed_sd.to_numpy(dtype=float) ** 2
    result = pool(y, v, f"{PRIMARY}:all six, seed weights")
    result["verdict"] = verdict(result)
    result["verdict_dl"] = verdict(result, "tau_dl")
    pooled_rows.append(result)

    print(f"\n=== pre-declared floor sensitivity: dropping delta_phi <= 0 removes {dropped}")
    for descriptor in DESCRIPTORS:
        y = table.loc[keep, f"{descriptor}_delta"].to_numpy(dtype=float)
        v = table.loc[keep, f"{descriptor}_se"].to_numpy(dtype=float) ** 2
        result = pool(y, v, f"{descriptor}:above floor")
        result["verdict"] = verdict(result)
        result["verdict_dl"] = verdict(result, "tau_dl")
        pooled_rows.append(result)
    result = pool(table.loc[keep, f"{PRIMARY}_delta"].to_numpy(dtype=float),
                  table.loc[keep, "seed_sd"].to_numpy(dtype=float) ** 2,
                  f"{PRIMARY}:above floor, seed weights")
    result["verdict"] = verdict(result)
    result["verdict_dl"] = verdict(result, "tau_dl")
    pooled_rows.append(result)

    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(OUT / "pooled.csv", index=False)
    print("\n=== pooled, random effects, REML with a Hartung-Knapp interval")
    print(pooled[["set", "k", "pooled", "ci_low", "ci_high", "tau", "tau_dl", "i_squared",
                  "q", "q_p", "verdict", "verdict_dl"]].round(4).to_string(index=False))

    # --- the moderator
    y = table[f"{PRIMARY}_delta"].to_numpy(dtype=float)
    v = table[f"{PRIMARY}_se"].to_numpy(dtype=float) ** 2
    found = moderator(ROWS, y, v)
    print("\n=== the declared moderator: the task fixes the figure")
    print(f"    coefficient {found['coefficient']:+.4f}  (threshold +0.0500)")
    print(f"    residual tau {found['tau_residual']:.4f}  "
          f"against unconditional tau {found['tau_unconditional']:.4f}")
    for entry in found["permutation"]:
        print(f"    {entry['statistic']:>10}: observed {entry['observed']:+.4f}, "
              f"{entry['at_least_as_extreme']} of {entry['permutations']} at least as extreme, "
              f"p = {entry['p_exact']:.4f} (attainable minimum "
              f"{entry['p_attainable_minimum']:.4f}), most extreme: {entry['is_most_extreme']}")
    primary_permutation = found["permutation"][0]
    h12 = (found["coefficient"] >= 0.05) and primary_permutation["is_most_extreme"]
    print(f"    => {'H12 holds' if h12 else 'H13 holds'}, by the registered criteria")
    save_json({**found, "h12_holds": bool(h12)}, OUT / "moderator.json")
    pd.DataFrame(found["permutation"]).to_csv(OUT / "moderator.csv", index=False)

    # --- power
    power = table[["cohort", f"{PRIMARY}_n_units", f"{PRIMARY}_delta", f"{PRIMARY}_se",
                   f"{PRIMARY}_mde80"]].copy()
    pooled_primary = float(pooled.loc[pooled["set"] == f"{PRIMARY}:all six", "pooled"].iloc[0])
    power["pooled_primary"] = pooled_primary
    power["could_detect_pooled"] = power[f"{PRIMARY}_mde80"] <= abs(pooled_primary)
    power.to_csv(OUT / "power.csv", index=False)
    print("\n=== minimum detectable effect at 80 % power, against the pooled primary "
          f"({pooled_primary:+.4f})")
    print(power.round(4).to_string(index=False))

    # --- variance components
    print("\n=== variance components of the primary margin, over cohort, seed and repeat")
    components = variance_components(seeds)
    components.to_csv(OUT / "variance_components.csv", index=False)
    print(components.round(4).to_string(index=False))

    table.to_csv(OUT / "per_cohort.csv", index=False)
    save_json(
        {
            "addendum": "H",
            "primary_descriptor": PRIMARY,
            "rows": [row.key for row in ROWS],
            "seeds": {"bootstrap": BOOTSTRAP, "randomization": RANDOMIZATION_SEED},
            "mde_factor": MDE_FACTOR,
            "regression_control_worst_gap": worst_gap,
            "floor_sensitivity_dropped": dropped,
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
