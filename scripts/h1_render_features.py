"""Step 1 — audit every recording, render the declared variants, extract LPQ, fix the splits.

One pass per cohort. For each recording it writes an audit row, renders every encoding the
cohort's channels permit in both declared geometry arms (V0 fitted per recording with a 4 px
stroke, V3 fixed physical scale with an 8 px stroke), and stores the 768-D LPQ-RGB descriptor
of each image. It then builds the screening and confirmation participant splits and
checksums them, so no later step can quietly resplit.

    .venv/Scripts/python scripts/h1_render_features.py [cohort ...]
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    CONFIRMATION, ENCODING_SIGNALS, N_JOBS, RUNS, VALIDATION, Cohort, resolve_cohorts, save_json,
)

from pdhms_restart.evaluation import build_splits  # noqa: E402
from pdhms_restart.lpq import extract  # noqa: E402
from pdhms_restart.scaled_image import render_variant  # noqa: E402


V0 = {"id": "V0", "line_width_px": 4, "fixed_scale": False}
V3 = {"id": "V3", "line_width_px": 8, "fixed_scale": True}
GEOMETRIES = (V0, V3)
FIXED_SCALE_DRAWABLE_PX = 472.0
FIXED_SCALE_PERCENTILE = 99.0


def contact_extent(points: np.ndarray) -> float:
    """Larger side of the contact bounding box, in native device units."""

    contact = points[:, 3] > 0
    if not np.any(contact):
        return 0.0
    width = float(points[contact, 1].max() - points[contact, 1].min())
    height = float(points[contact, 0].max() - points[contact, 0].min())
    return max(width, height)


def task_scales(cohort: Cohort, samples: list) -> dict[int, float]:
    """Label-free pixels per device unit for every task slot (geometry arm V3).

    The reference extent of a task is a percentile over *every* recording of that task, test
    recordings included. No label is read, so no class information reaches the renderer, but the
    scale is transductive: it is a property of the whole cohort rather than of one recording.
    Only the V3 arm uses it; every cohort number the paper reports comes from V0, which fits each
    recording to the canvas on its own.
    """

    extents: dict[int, list[float]] = {}
    for sample in samples:
        extents.setdefault(sample.task_id, []).append(contact_extent(cohort.load(sample)))
    scales: dict[int, float] = {}
    for task_id, values in extents.items():
        reference = float(np.percentile(values, FIXED_SCALE_PERCENTILE))
        scales[task_id] = FIXED_SCALE_DRAWABLE_PX / max(reference, 1e-9)
    return scales


def process(cohort: Cohort, sample, scales: dict[int, float]) -> tuple[dict, dict, dict]:
    """Audit, render and describe one recording in every declared variant."""

    audit = cohort.reader.audit_samples([sample], cohort.root).iloc[0].to_dict()
    points = cohort.load(sample)
    row: dict[str, object] = {
        "subject_id": sample.subject_id,
        "task_id": sample.task_id,
        "repetition_id": sample.repetition_id,
        "label": sample.label,
        "task_name": getattr(sample, "task_name", ""),
        "source_path": sample.path.relative_to(cohort.root).as_posix(),
        "source_task": getattr(sample, "source_task", sample.task_id),
    }
    features: dict[str, np.ndarray] = {}
    for geometry in GEOMETRIES:
        px_per_unit = scales[sample.task_id] if geometry["fixed_scale"] else None
        for encoding in cohort.encodings:
            variant = f"{geometry['id']}_{encoding}"
            raster, clipped = render_variant(
                points,
                ENCODING_SIGNALS[encoding],
                line_width_px=geometry["line_width_px"],
                px_per_unit=px_per_unit,
            )
            path = (
                cohort.images_dir(variant)
                / f"task_{sample.task_id:02d}"
                / f"{sample.subject_id}_task_{sample.task_id:02d}.png"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(raster, mode="RGB").save(path, format="PNG", optimize=True)
            row[f"image_{variant}"] = path.relative_to(RUNS).as_posix()
            row[f"clipped_{variant}"] = float(clipped)
            features[variant] = extract(raster)
    return row, audit, features


def main() -> None:
    for cohort in resolve_cohorts(sys.argv[1:]):
        started = time.perf_counter()
        samples = cohort.reader.index_samples(cohort.root, list(cohort.tasks))
        subjects = {sample.subject_id for sample in samples}
        print(
            f"\n=== {cohort.name}: {len(samples)} recordings, {len(subjects)} participants, "
            f"{len(cohort.encodings)} encodings x {len(GEOMETRIES)} geometries",
            flush=True,
        )
        scales = task_scales(cohort, samples)
        print("  V3 px per device unit:", {k: round(v, 5) for k, v in scales.items()}, flush=True)

        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=N_JOBS, batch_size=2, verbose=1)(
                delayed(process)(cohort, sample, scales) for sample in samples
            )
        rows, audits, features = zip(*results)
        metadata = pd.DataFrame(rows)
        audit = pd.DataFrame(audits)
        cohort.features_dir().mkdir(parents=True, exist_ok=True)
        metadata.to_csv(cohort.features_dir() / "metadata.csv", index=False)
        audit.to_csv(cohort.out_dir("audit") / "dataset_audit.csv", index=False)

        for geometry in GEOMETRIES:
            for encoding in cohort.encodings:
                variant = f"{geometry['id']}_{encoding}"
                matrix = np.vstack([item[variant] for item in features]).astype(np.float32)
                np.savez_compressed(
                    cohort.features_dir() / f"{variant}_lpq_rgb.npz", features=matrix
                )

        splits_summary = {}
        for name, design in (("screening", VALIDATION), ("confirmation", CONFIRMATION)):
            splits = build_splits(
                metadata,
                repeats=design["repeats"],
                outer_folds=design["outer_folds"],
                inner_folds=design["inner_folds"],
                master_seed=design["master_seed"],
            )
            text = json.dumps(splits, sort_keys=True, separators=(",", ":"))
            splits["checksum"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            save_json(splits, cohort.out_dir("splits") / f"{name}.json")
            splits_summary[name] = {
                "master_seed": design["master_seed"],
                "checksum": splits["checksum"],
                "outer_splits": len(splits["outer_splits"]),
            }

        participants = metadata.drop_duplicates("subject_id")
        summary = {
            "cohort": cohort.name,
            "title": cohort.title,
            "recordings": int(len(metadata)),
            "participants": int(metadata.subject_id.nunique()),
            "participants_by_label": participants.label.value_counts().to_dict(),
            "recordings_by_task": metadata.task_id.value_counts().sort_index().to_dict(),
            "encodings": list(cohort.encodings),
            "geometries": [geometry["id"] for geometry in GEOMETRIES],
            "v3_px_per_unit": {str(k): v for k, v in scales.items()},
            "v3_clipped_contact_fraction_max": float(
                max(metadata[f"clipped_V3_{encoding}"].max() for encoding in cohort.encodings)
            ),
            "count_mismatches": int((~audit.count_matches).sum()),
            "nonfinite": int((~audit.finite).sum()),
            "invalid_state": int((~audit.state_values_valid).sum()),
            "duplicate_timestamps_removed": int(audit.duplicate_timestamps_removed.sum()),
            "gap_breaks_inserted": int(audit.gap_breaks_inserted.sum()),
            "negative_steps_on_contact_after_repair": int(audit.negative_timestamp_steps.sum()),
            "zero_steps_on_contact_after_repair": int(audit.zero_timestamp_steps.sum()),
            "recordings_without_contact_segments": int((audit.surface_segments == 0).sum()),
            "splits": splits_summary,
            "seconds": round(time.perf_counter() - started, 1),
        }
        save_json(summary, cohort.out_dir("audit") / "h1_summary.json")
        print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
