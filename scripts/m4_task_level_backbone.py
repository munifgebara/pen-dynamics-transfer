"""Addendum J, H20 and H21 --- the parts the per-cohort runner does not cover.

Addendum I pooled the within-descriptor margin over thirty task slots under LPQ and under the 2015
backbone. H21 asks the same question of DINOv2: pooled $\\Delta_w$ over the thirty slots, the 90 %
interval, against the standing margin $\\delta = 0.03$ and the four outcomes of addendum I.

The addendum is explicit that **H21 is close to structural and is registered for completeness, not
as evidence**: when the inner selector picks the static arm the two arms coincide and the margin is
zero by construction. Nothing in the paper rests on it. What this script is really for is the two
things beside it --- the pre-declared sensitivity sets J-sens 1 and J-sens 3, and the rank
correlation between the LPQ and DINOv2 slot margins, which addendum J lists under *measured but not
tested*.

**Nothing is rendered, no feature is recomputed, no model is fitted, no split is drawn and no arm is
re-picked.** Every number is a re-slice of the ``task_predictions.csv.gz`` the ``j1_backbone`` runs
wrote, through the same :func:`m2_task_level.slot_margin` and the same :func:`m1_across_cohorts.pool`
as addendum I, with the bootstrap and randomisation seeds of PROTOCOL-common section 7.

H20 is the floor guard: the margin of the best real arm over the two-number acquisition floor of
addendum D, recomputed with DINOv2 among the real arms. It is registered in the direction we
*expect* rather than the direction we would prefer --- Drotar-Dobes staying below its floor and
PaHaW staying at it --- so clearing a floor would have to be reported as a failure of H20 and as
good news in the same sentence.

    .venv/Scripts/python scripts/m4_task_level_backbone.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS, save_json  # noqa: E402
from m1_across_cohorts import ROWS, pool  # noqa: E402
from m2_task_level import (  # noqa: E402
    COHORTS, DELTA, MIN_UNITS, TOST_HIGH, TOST_LOW, outcome, slot_margin,
)

OUT = RUNS / "task_level_backbone"

#: The j1_backbone step of each cohort, by the key addendum I gave it.
STEPS = {
    "pahaw": RUNS / "pahaw" / "j1_backbone",
    "parkinsonhw_clean": RUNS / "parkinsonhw" / "j1_backbone_clean",
    "zhu": RUNS / "zhu" / "j1_backbone",
    "diagramo": RUNS / "diagramo" / "j1_backbone",
    "drotar": RUNS / "drotar" / "j1_backbone",
    "chartraj": RUNS / "chartraj" / "j1_backbone",
}

ARMS = ("dinov2_selected", "dinov2_static")

#: J-sens 2 is the mean-pooled patch token, reported beside the primary and never substituted for
#: it. It lives in its own step, so the two prediction files are read side by side and concatenated
#: before any margin is taken. When the step is absent the sensitivity is reported as absent rather
#: than quietly skipped.
SENS_ARMS = ("dinov2_mean_selected", "dinov2_mean_static")
SENS_STEPS = {
    "pahaw": RUNS / "pahaw" / "j1_sens",
    "parkinsonhw_clean": RUNS / "parkinsonhw" / "j1_sens_clean",
    "zhu": RUNS / "zhu" / "j1_sens",
    "diagramo": RUNS / "diagramo" / "j1_sens",
    "drotar": RUNS / "drotar" / "j1_sens",
    "chartraj": RUNS / "chartraj" / "j1_sens",
}


def pooled_interval(result: dict, level: float = 0.90) -> tuple[float, float]:
    """The Hartung-Knapp interval at a stated level, from the pieces :func:`pool` returns.

    Addendum I reads its two one-sided tests off the 90 % interval; :func:`pool` reports 95 % for
    continuity with every other table. Both come from the same estimate and the same standard
    error, so the level is a quantile, not a second analysis.
    """

    t = float(sps.t.ppf(0.5 + level / 2.0, result["k"] - 1))
    return result["pooled"] - t * result["se_hk"], result["pooled"] + t * result["se_hk"]


def pooled_outcome(result: dict) -> str:
    """The four declared outcomes of addendum I, read off the pooled 90 % interval."""

    low, high = pooled_interval(result)
    return outcome({"ci90_low": low, "ci90_high": high})


def slot_table() -> pd.DataFrame:
    cohorts = [replace(cohort, step=STEPS[cohort.key]) for cohort in COHORTS]
    missing = [c.key for c in cohorts if not (c.step / "task_predictions.csv.gz").exists()]
    if missing:
        raise SystemExit(
            f"the j1_backbone run is missing for {missing}. Run "
            "`m3_frozen_backbone.py evaluate` first; this layer fits nothing itself."
        )
    rows = []
    for cohort in cohorts:
        frame = pd.read_csv(cohort.step / "task_predictions.csv.gz", dtype={"subject_id": str})
        sens = SENS_STEPS[cohort.key] / "task_predictions.csv.gz"
        if sens.exists():
            frame = pd.concat(
                [frame, pd.read_csv(sens, dtype={"subject_id": str})], ignore_index=True
            )
        available = sorted(int(value) for value in frame.task_id.unique())
        if set(available) != set(cohort.slots):
            raise SystemExit(
                f"{cohort.key}: the run holds slots {available}, addendum I fixed "
                f"{sorted(cohort.slots)}"
            )
        arms = set(frame.arm.unique())
        for slot in available:
            sliced = frame[frame.task_id == slot]
            row = {"cohort": cohort.key, "title": cohort.title, "slot": slot,
                   "task": cohort.slots[slot], "imposed": slot in cohort.imposed}
            row.update(slot_margin(sliced, *ARMS))
            row["outcome"] = outcome(row)
            if set(SENS_ARMS) <= arms:
                sens = slot_margin(sliced, *SENS_ARMS)
                row.update({f"mean_{k}": v for k, v in sens.items()})
                row["mean_outcome"] = outcome(sens)
            rows.append(row)
    return pd.DataFrame(rows)


def rank_agreement(table: pd.DataFrame) -> dict:
    """Do the two descriptors rank the slots the same way? Measured, not tested.

    Addendum J lists this under *what is measured but not tested*: no threshold is declared for it
    and no hypothesis rests on it. It is here because a reader will ask whether the slots where the
    encoding helps are the same slots under both descriptors, and the answer is cheap.
    """

    prior = RUNS / "task_level" / "per_slot.csv"
    if not prior.exists():
        return {"available": False, "reason": f"{prior} has not been written"}
    earlier = pd.read_csv(prior)[["cohort", "slot", "delta", "resnet18_delta"]].rename(
        columns={"delta": "lpq_delta"}
    )
    joined = table[["cohort", "slot", "delta"]].merge(earlier, on=["cohort", "slot"], how="inner")
    if len(joined) != len(table):
        return {"available": False, "reason": f"joined {len(joined)} of {len(table)} slots"}
    out = {"available": True, "k": int(len(joined))}
    for name, column in (("lpq", "lpq_delta"), ("resnet18", "resnet18_delta")):
        rho, p_value = sps.spearmanr(joined.delta, joined[column])
        out[f"spearman_vs_{name}"] = round(float(rho), 4)
        out[f"spearman_vs_{name}_p"] = round(float(p_value), 4)
    return out


def floor_check() -> pd.DataFrame:
    """H20: does a stronger descriptor lift a cohort off its acquisition floor?

    The floor and the real arms come from the run addendum D and addendum H read, so the margin
    printed here is the margin the paper prints, with the DINOv2 arms added to the pool of real
    arms and nothing else changed.
    """

    rows = []
    for row in ROWS:
        floor_summary = pd.read_csv(row.floor / "summary.csv")
        scores = dict(
            floor_summary[["arm", "participant_macro_f1"]].itertuples(index=False, name=None)
        )
        floor = float(scores["capture_artifact"])
        real = {arm: float(value) for arm, value in scores.items()
                if arm not in {"capture_artifact", "acquisition_nuisance"}}
        before = max(real, key=real.get)

        backbone_path = STEPS[row.key] / "summary.csv"
        added = {}
        if backbone_path.exists():
            backbone = pd.read_csv(backbone_path)
            added = {
                arm: float(value)
                for arm, value in backbone[["arm", "participant_macro_f1"]].itertuples(
                    index=False, name=None
                )
                if arm.startswith("dinov2")
            }
        with_backbone = {**real, **added}
        after = max(with_backbone, key=with_backbone.get)
        rows.append(
            {
                "cohort": row.key,
                "floor": round(floor, 4),
                "best_real_before": before,
                "margin_before": round(real[before] - floor, 4),
                "best_real_after": after,
                "margin_after": round(with_backbone[after] - floor, 4),
                "backbone_arms_available": bool(added),
            }
        )
    return pd.DataFrame(rows)


def h20_verdict(table: pd.DataFrame) -> dict:
    """The two conditions addendum J declared, each read on its own cohort."""

    def margin(key: str) -> float:
        return float(table.loc[table.cohort == key, "margin_after"].iloc[0])

    drotar, pahaw = margin("drotar"), margin("pahaw")
    drotar_below = drotar < 0.0
    pahaw_at_floor = abs(pahaw) <= DELTA
    holds = drotar_below and pahaw_at_floor
    return {
        "drotar_margin": round(drotar, 4),
        "drotar_still_below_its_floor": drotar_below,
        "pahaw_margin": round(pahaw, 4),
        "pahaw_within_the_declared_band": pahaw_at_floor,
        "verdict": "H20 holds" if holds else "H20 FAILS",
        "note": (
            "A failure here is a cohort clearing its floor, which is good news reported as a "
            "failed hypothesis, because H20 was registered in the direction we expect."
        ),
    }


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    table = slot_table()
    print(f"=== the thirty slots under DINOv2 ({len(table)} rows)")
    print(table[["cohort", "slot", "task", "imposed", "n_units", "score_static",
                 "score_selected", "delta", "ci90_low", "ci90_high", "outcome",
                 "mde80"]].round(4).to_string(index=False))
    table.to_csv(OUT / "per_slot.csv", index=False)

    kept = table[table.n_units >= MIN_UNITS]
    if len(kept) < len(table):
        print(f"\n  {len(table) - len(kept)} slot(s) below the declared {MIN_UNITS}-unit floor "
              "and excluded from pooling")

    sets = {
        "dinov2: all thirty": kept,
        "dinov2: J-sens 1, without PaHaW": kept[kept.cohort != "pahaw"],
        "dinov2: J-sens 3, figure imposed": kept[kept.imposed],
        "dinov2: shape informative, for contrast": kept[~kept.imposed],
    }
    if "mean_delta" in kept:
        sets["dinov2: J-sens 2, mean-pooled patch tokens"] = kept

    pooled = []
    for label, frame in sets.items():
        if "J-sens 2" in label:
            result = pool(frame.mean_delta.to_numpy(), frame.mean_se.to_numpy() ** 2, label)
        else:
            result = pool(frame.delta.to_numpy(), frame.se.to_numpy() ** 2, label)
        low, high = pooled_interval(result)
        result["ci90_low"], result["ci90_high"] = low, high
        result["outcome"] = pooled_outcome(result)
        pooled.append(result)
    pooled_table = pd.DataFrame(pooled)
    print(f"\n=== H21: pooled, 90 % interval, against the standing margin {DELTA}")
    print(pooled_table[["set", "k", "pooled", "ci90_low", "ci90_high", "outcome", "tau",
                        "i_squared", "q_p"]].round(6).to_string(index=False))
    pooled_table.to_csv(OUT / "pooled.csv", index=False)

    primary = pooled[0]
    verdict = (
        "H21 holds: the pooled margin is equivalent to zero"
        if primary["outcome"] == "equivalent"
        else f"H21 FAILS: the pooled outcome is {primary['outcome']}"
    )
    print(f"\n  --> {verdict}")
    print("      Addendum J registered this as close to structural and rests no argument on it.")
    if "mean_delta" not in kept:
        print("      J-sens 2 (mean-pooled patch tokens) was not evaluated: run "
              "`m3_frozen_backbone.py sens` for it.")

    print()
    print("=== H20: the floor guard, with DINOv2 among the real arms")
    floors = floor_check()
    print(floors.to_string(index=False))
    floors.to_csv(OUT / "floor.csv", index=False)
    h20 = h20_verdict(floors)
    print(f"  Drotar-Dobes {h20['drotar_margin']:+.4f} (below its floor: "
          f"{h20['drotar_still_below_its_floor']}), PaHaW {h20['pahaw_margin']:+.4f} "
          f"(inside +-{DELTA}: {h20['pahaw_within_the_declared_band']})")
    print(f"  --> {h20['verdict']}")

    agreement = rank_agreement(table)
    print("\n=== measured, not tested: do the descriptors rank the slots alike?")
    print(f"  {agreement}")

    save_json(
        {
            "arms": list(ARMS),
            "sensitivity_arms_present": "mean_delta" in kept,
            "slots": int(len(table)),
            "pooled_primary": {k: primary[k] for k in
                               ("pooled", "ci90_low", "ci90_high", "outcome", "tau", "i_squared")},
            "h21_verdict": verdict,
            "h20": h20,
            "rank_agreement": agreement,
            "delta": DELTA,
            "tost_interval": [TOST_LOW, TOST_HIGH],
            "min_units": MIN_UNITS,
            "seconds": round(time.perf_counter() - started, 1),
        },
        OUT / "manifest.json",
    )


if __name__ == "__main__":
    main()
