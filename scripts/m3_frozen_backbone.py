"""Addendum J --- the modern frozen backbone, with corrections J-1 and J-2.

One question, asked by every reviewer in one line: *your conclusion is that the corpora lack the
precision to resolve the effect --- how do you know the limit is not your descriptor?* Until now
the honest answer was "our second descriptor is a frozen ResNet18 from 2015". This layer replaces
that answer with a measurement.

**What it does not do.** It adds no participant, draws no partition, re-renders nothing and cannot
resolve the margin of 0.03 at slot level. Every claim of the paper about transfer, equivalence and
the acquisition floor stands or falls without it.

Three stages, so the expensive one is never repeated by accident::

    .venv/Scripts/python scripts/m3_frozen_backbone.py extract  [cohort ...]
    .venv/Scripts/python scripts/m3_frozen_backbone.py evaluate [cohort ...]
    .venv/Scripts/python scripts/m3_frozen_backbone.py sens     [cohort ...]
    .venv/Scripts/python scripts/m3_frozen_backbone.py report

``extract`` embeds the images that are already on disk, writes one ``.npz`` per variant and skips
what it already wrote. ``evaluate`` runs the four arms of the addendum on the **existing
confirmation splits**. ``report`` reads what the two wrote, beside the addendum F outputs, and
prints H18 and H19 with the direction each was registered in.

The arms, fixed in the addendum and not chosen here:

* ``dinov2_static``   --- the bare trace under DINOv2. The baseline a DINOv2 margin needs.
* ``dinov2_selected`` --- the minimaps under DINOv2, encoding chosen inside training.
* ``dinov2_open``     --- correction J-2: the same selection with the bare trace as a candidate.
* ``lpq_open``        --- correction J-2: the same, under LPQ, so H18 has something to compare to.

``*_static`` and ``*_selected`` of addendum F are untouched, so no published number moves.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a1_parkinsonhw_source import SOURCE_POSITIVE, annotated_metadata, evaluate  # noqa: E402
from common import (  # noqa: E402
    COHORTS, CONFIRMATION, N_JOBS, RUNS, Cohort, load_json, load_metadata, resolve_cohorts,
    save_json,
)
from h5_competitive import run as competitive_run  # noqa: E402

from pdhms_restart.dinov2_features import MODEL_ID, embed, load_frozen_dinov2  # noqa: E402
from pdhms_restart.transfer_features import configure_determinism, prepared_image  # noqa: E402


STEP = "j1_backbone"
CLEAN_STEP = "j1_backbone_clean"
ARMS = ("dinov2_static", "dinov2_selected", "dinov2_open", "lpq_open")

#: J-sens 2: mean-pooled patch tokens instead of the CLS token, "reported beside the primary and
#: never substituted for it". It goes into its own step for exactly that reason --- a sensitivity
#: that can overwrite the primary is not a sensitivity.
SENS_STEP = "j1_sens"
SENS_CLEAN_STEP = "j1_sens_clean"
SENS_ARMS = ("dinov2_mean_static", "dinov2_mean_selected")
MANIFEST = RUNS / "addendum_j_manifest.json"
BATCH = 256

#: Correction J-1. Recorded in the manifest of every run so the bytes can be traced to a resampler.
RESAMPLER = "PIL BILINEAR, via lpq.preprocess, the ResNet18 arm's own"

#: Cohort key in this report, and the addendum F step its LPQ and ResNet18 numbers come from.
PRIOR = {
    "parkinsonhw_clean": ("parkinsonhw", "f1_within_descriptor_clean", CLEAN_STEP),
    "zhu": ("zhu", "f1_within_descriptor", STEP),
    "diagramo": ("diagramo", "f1_within_descriptor", STEP),
    "drotar": ("drotar", "f1_within_descriptor", STEP),
    "pahaw": ("pahaw", "f1_within_descriptor", STEP),
    "chartraj": ("chartraj", "f1_within_descriptor", STEP),
}


def variants(cohort: Cohort) -> list[str]:
    """V0 only: the geometry the ResNet18 arm this layer compares against uses."""

    return [f"V0_{encoding}" for encoding in cohort.encodings]


def prepare_batch(chunk):
    """Decode and prepare one batch of images across cores. No label is visible here."""

    return Parallel(n_jobs=N_JOBS)(
        delayed(lambda path: prepared_image(path)[0])(path) for path in chunk
    )


def extract(cohorts: list[Cohort], force: bool = False) -> dict:
    configure_determinism()
    model, identity = load_frozen_dinov2()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"frozen {MODEL_ID} on {device}")
    for entry in identity["weight_files"]:
        print(f"  {entry['file']}: {entry['bytes']} bytes, sha256 {entry['sha256'][:16]}")

    done = {}
    for cohort in cohorts:
        started = time.perf_counter()
        metadata = load_metadata(cohort)
        images = 0
        for variant in variants(cohort):
            target = cohort.features_dir() / f"{variant}_dinov2.npz"
            companion = cohort.features_dir() / f"{variant}_dinov2_mean.npz"
            if target.exists() and companion.exists() and not force:
                print(f"  {cohort.name} {variant}: already extracted")
                continue
            paths = [RUNS / value for value in metadata[f"image_{variant}"]]
            with parallel_config(backend="loky", inner_max_num_threads=1):
                result = embed(
                    model, paths, device=device, batch_size=BATCH, prepare_batch=prepare_batch
                )
            if result.cls.shape != (len(metadata), 768):
                raise ValueError(f"{variant}: {result.cls.shape} is not (n, 768).")
            if not result.first_batch_bitwise_repeatable:
                raise RuntimeError(f"{variant}: the first batch was not bitwise repeatable.")
            np.savez_compressed(target, features=result.cls)
            np.savez_compressed(companion, features=result.patch_mean)
            images += len(paths)
            print(f"  {cohort.name} {variant}: {len(paths)} images -> 768-D", flush=True)
        done[cohort.name] = {
            "variants": len(variants(cohort)),
            "images_embedded": images,
            "recordings": int(len(metadata)),
            "seconds": round(time.perf_counter() - started, 1),
        }
    return {"identity": identity, "device": device, "resampler": RESAMPLER,
            "batch_size": BATCH, "cohorts": done}


def clean_sub_cohort(arms: tuple[str, ...] = ARMS, step: str = CLEAN_STEP) -> tuple[Path, pd.DataFrame]:
    """ParkinsonHW restricted to new_dataset PD plus the controls, as addendum C2 declared."""

    cohort = COHORTS["parkinsonhw"]
    metadata = annotated_metadata()
    rows = np.flatnonzero(
        (metadata.source_dir.to_numpy() == SOURCE_POSITIVE)
        | (metadata.label.to_numpy() == cohort.negative_label)
    )
    out = cohort.out_dir(step)
    summary = evaluate(
        metadata, rows, "label", cohort.positive_label, list(arms), out,
        "J1 new_dataset PD + controls, confirmation splits, DINOv2 arms",
        design=CONFIRMATION,
    )
    return out, summary


def selection_rate(predictions: pd.DataFrame, arm: str) -> float:
    """H18: the share of outer folds whose open selection is not the bare trace."""

    frame = predictions[predictions.arm == arm].drop_duplicates(["repeat", "outer_fold"])
    if frame.empty:
        return float("nan")
    return float((frame.selected_representation != "static").mean())


def scores_of(path: Path) -> dict:
    frame = pd.read_csv(path / "summary.csv")[["arm", "participant_macro_f1"]]
    return dict(frame.itertuples(index=False, name=None))


def report() -> None:
    """H18 and H19, each printed beside the direction it was registered in."""

    rows = []
    for name, (cohort_name, prior_step, step) in PRIOR.items():
        cohort = COHORTS[cohort_name]
        new, old = cohort.step_dir(step), cohort.step_dir(prior_step)
        missing = [p for p in (new, old) if not (p / "summary.csv").exists()]
        if missing:
            print(f"  {name}: not yet run ({', '.join(str(p.name) for p in missing)})")
            continue
        score, before = scores_of(new), scores_of(old)
        predictions = pd.read_csv(new / "task_predictions.csv.gz")
        rows.append(
            {
                "cohort": name,
                "lpq_static": round(before["lpq_static"], 4),
                "resnet18_static": round(before["resnet18_static"], 4),
                "dinov2_static": round(score["dinov2_static"], 4),
                "dw_lpq": round(before["lpq_selected"] - before["lpq_static"], 4),
                "dw_resnet18": round(before["resnet18_selected"] - before["resnet18_static"], 4),
                "dw_dinov2": round(score["dinov2_selected"] - score["dinov2_static"], 4),
                "open_lpq": round(selection_rate(predictions, "lpq_open"), 3),
                "open_dinov2": round(selection_rate(predictions, "dinov2_open"), 3),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        print("nothing to report yet")
        return
    print(table.to_string(index=False))
    h18 = int((table.open_dinov2 < table.open_lpq).sum())
    h19 = int((table.dinov2_static > table.lpq_static).sum())
    print()
    for label, count in (
        ("H18 selection turns away from minimaps, declared down", h18),
        ("H19 DINOv2 raises the bare trace, declared up", h19),
    ):
        # A partial run has no verdict. Printing FAILS before all six cohorts are in would be a
        # verdict read off missing data, which is the one thing this project must not do.
        if len(table) < len(PRIOR):
            verdict = f"incomplete, {len(PRIOR) - len(table)} cohort(s) still to run"
        else:
            verdict = "holds" if count >= 5 else "FAILS"
        print(f"{label}, holds at 5 of 6: {count} of {len(table)} -> {verdict}")
    save_json(
        {"per_cohort": rows, "h18_cohorts_down": h18, "h19_cohorts_up": h19,
         "cohorts_reported": len(table)},
        RUNS / "addendum_j_report.json",
    )


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    rest = [value for value in sys.argv[2:] if not value.startswith("-")]
    force = "--force" in sys.argv
    cohorts = [cohort for cohort in resolve_cohorts(rest) if cohort.clinical]

    if stage == "extract":
        started = time.perf_counter()
        record = extract(cohorts, force=force)
        record["seconds"] = round(time.perf_counter() - started, 1)
        previous = load_json(MANIFEST) if MANIFEST.exists() else {}
        previous.setdefault("extractions", []).append(record)
        save_json(previous, MANIFEST)
        print(f"\nextraction written, {record['seconds']} s")
        return

    if stage == "evaluate":
        started = time.perf_counter()
        for cohort in cohorts:
            competitive_run(cohort, "confirmation", STEP, ARMS)
            if cohort.name == "parkinsonhw":
                clean_sub_cohort()
        previous = load_json(MANIFEST) if MANIFEST.exists() else {}
        previous.setdefault("evaluations", []).append(
            {"cohorts": [cohort.name for cohort in cohorts], "arms": list(ARMS),
             "splits": "confirmation", "step": STEP,
             "seconds": round(time.perf_counter() - started, 1)}
        )
        save_json(previous, MANIFEST)
        return

    if stage == "sens":
        started = time.perf_counter()
        for cohort in cohorts:
            competitive_run(cohort, "confirmation", SENS_STEP, SENS_ARMS)
            if cohort.name == "parkinsonhw":
                clean_sub_cohort(SENS_ARMS, SENS_CLEAN_STEP)
        previous = load_json(MANIFEST) if MANIFEST.exists() else {}
        previous.setdefault("sensitivity", []).append(
            {"cohorts": [cohort.name for cohort in cohorts], "arms": list(SENS_ARMS),
             "splits": "confirmation", "step": SENS_STEP,
             "seconds": round(time.perf_counter() - started, 1)}
        )
        save_json(previous, MANIFEST)
        return

    if stage == "report":
        report()
        return

    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
