"""Addendum G, read — the measured split-to-split spread of the headline margin.

Applies the reading rule the addendum fixed before `g1_split_noise.py` was run:

1. The reported numbers are never replaced, by a seed median or anything else.
2. A measured spread wider than ±0.03 in a cohort restates the reading rule for that cohort at
   the measured width. This direction can only retract claims.
3. A measured spread narrower than ±0.03 does not move the rule. The study does not get to
   tighten its own reading rule after seeing which way that would help.
4. A reported Δ outside the 5th-95th percentile of its own seed distribution is reported as the
   reported split having been unusual, with both numbers printed.
5. No seed is dropped. A seed whose run failed is counted as a failure, not removed.

    .venv/Scripts/python scripts/g2_split_noise_report.py

Writes `runs/addendum_g_table.csv` and prints the table that goes in the addendum.
"""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RUNS  # noqa: E402
from g1_split_noise import CLEAN_STEP, SEEDS, STEP  # noqa: E402

#: The minimap arm is fixed per cohort in Addendum G, from the already-reported confirmation
#: result, because re-picking it per seed would be selection on the split. The second element is
#: the step that reports that cohort, which is where the reported Δ is read from.
FIXED = {
    "zhu": ("resnet18_selected", "e4_confirmation", STEP),
    "drotar": ("lpq_selected", "e4_confirmation", STEP),
    "pahaw": ("lpq_selected", "e4_confirmation", STEP),
    "diagramo": ("resnet18_selected", "e4_confirmation", STEP),
    "chartraj": ("resnet18_selected", "e4_confirmation", STEP),
    "parkinsonhw": ("resnet18_selected", "e4_confirmation", STEP),
    # The variant the paper actually reports for that base.
    "parkinsonhw-clean": ("resnet18_selected", "c2_clean_confirmation", CLEAN_STEP),
}

BASELINE = "lpq_static"
MINIMAP_ARMS = ("lpq_selected", "resnet18_selected")
RULE = 0.03


def reported_delta(cohort: str, step: str, arm: str) -> float | None:
    path = RUNS / cohort.replace("-clean", "") / step / "summary.csv"
    if not path.exists():
        return None
    scores = pd.read_csv(path).set_index("arm")["participant_macro_f1"]
    if arm not in scores.index or BASELINE not in scores.index:
        return None
    return float(scores[arm]) - float(scores[BASELINE])


def seed_rows(cohort: str, step_root: str) -> tuple[list[dict], list[int]]:
    """One row per seed that produced a summary, plus the seeds that failed."""

    base = RUNS / cohort.replace("-clean", "") / step_root
    rows, failed = [], []
    for seed in SEEDS:
        out = base / str(seed)
        if (out / "summary.csv").exists():
            scores = pd.read_csv(out / "summary.csv").set_index("arm")["participant_macro_f1"]
            rows.append({"seed": seed, **{a: float(v) for a, v in scores.items()}})
        elif (out / "failure.json").exists():
            failed.append(seed)
    return rows, failed


def main() -> None:
    table = []
    for cohort, (arm, step, step_root) in FIXED.items():
        rows, failed = seed_rows(cohort, step_root)
        if not rows:
            print(f"{cohort}: no seeds yet", flush=True)
            continue
        frame = pd.DataFrame(rows)
        if arm not in frame.columns or BASELINE not in frame.columns:
            print(f"{cohort}: {arm} or {BASELINE} absent from the seed runs")
            continue

        fixed = (frame[arm] - frame[BASELINE]).to_numpy()
        present = [a for a in MINIMAP_ARMS if a in frame.columns]
        repicked = (frame[present].max(axis=1) - frame[BASELINE]).to_numpy()
        reported = reported_delta(cohort, step, arm)

        p05, p95 = float(np.percentile(fixed, 5)), float(np.percentile(fixed, 95))
        half = (p95 - p05) / 2
        inside = reported is not None and p05 <= reported <= p95
        rank = (
            None if reported is None
            else float((fixed <= reported).mean())
        )

        table.append({
            "cohort": cohort,
            "arm": arm,
            "seeds": len(frame),
            "failed": len(failed),
            "reported_delta": reported,
            "seed_mean": float(fixed.mean()),
            "seed_sd": float(fixed.std(ddof=1)),
            "p05": p05,
            "p95": p95,
            "half_width": half,
            "wider_than_rule": half > RULE,
            "reported_inside": inside,
            "reported_percentile": rank,
            "baseline_sd": float(frame[BASELINE].std(ddof=1)),
            "arm_sd": float(frame[arm].std(ddof=1)),
            "repicked_mean": float(repicked.mean()),
            "selection_inflation": float(repicked.mean() - fixed.mean()),
            "failed_seeds": failed,
        })

    if not table:
        print("nothing to report yet")
        return

    out = pd.DataFrame(table)
    out.to_csv(RUNS / "addendum_g_table.csv", index=False)

    show = out[["cohort", "seeds", "failed", "reported_delta", "seed_mean", "seed_sd",
                "p05", "p95", "half_width", "reported_inside", "selection_inflation"]]
    print(show.round(4).to_string(index=False))
    print()

    wide = out[out.wider_than_rule]
    print(f"cohorts whose measured half-width exceeds the {RULE} rule: {len(wide)}")
    for _, r in wide.iterrows():
        print(f"   {r.cohort}: half-width {r.half_width:.4f} -- rule 2 applies, "
              f"claims that leaned on {RULE} are re-read at this width")

    outside = out[~out.reported_inside]
    print(f"\nreported margins outside their own 5th-95th percentile: {len(outside)}")
    for _, r in outside.iterrows():
        print(f"   {r.cohort}: reported {r.reported_delta:+.4f}, seeds "
              f"[{r.p05:+.4f}, {r.p95:+.4f}] -- rule 4, the reported number stays")

    print(f"\nselection inflation, re-picking the arm per seed instead of fixing it:")
    for _, r in out.iterrows():
        print(f"   {r.cohort:<18} {r.selection_inflation:+.4f}")

    total_failed = int(out.failed.sum())
    print(f"\nfailed seeds, recorded and not dropped: {total_failed}")
    print(f"written to {RUNS / 'addendum_g_table.csv'}")


if __name__ == "__main__":
    main()
