"""Audit every recording, render the nine minimap encodings and extract LPQ features."""

from __future__ import annotations

import hashlib
import json
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image

from common import (DATASET_ROOT, ENCODING_ORDER, FEATURES, N_JOBS, RUNS, SIGNAL_CHANNELS, TASKS,
                    VALIDATION, save_json)
from pdhms_restart.data import Sample, audit_samples, index_samples, load_svc
from pdhms_restart.dynamic_image import (DynamicRenderConfig, render_dynamic_array,
                                         render_dynamic_triplet_array)
from pdhms_restart.evaluation import build_splits
from pdhms_restart.lpq import extract
from pdhms_restart.static_image import StaticRenderConfig, render_static_array


def process(sample: Sample) -> tuple[dict, dict, dict[str, np.ndarray]]:
    audit = audit_samples([sample], DATASET_ROOT).iloc[0].to_dict()
    _, points = load_svc(sample.path)
    dynamic = DynamicRenderConfig()
    row = {"subject_id": sample.subject_id, "task_id": sample.task_id, "repetition_id": sample.repetition_id,
           "label": sample.label, "task_name": sample.task_name, "source_task": sample.source_task,
           "source_path": sample.path.relative_to(DATASET_ROOT).as_posix()}
    features = {}
    for encoding in ENCODING_ORDER:
        if encoding == "static":
            rgb = render_static_array(points, StaticRenderConfig())
        elif len(SIGNAL_CHANNELS[encoding]) == 1:
            rgb, _ = render_dynamic_array(points, SIGNAL_CHANNELS[encoding][0], dynamic)
        else:
            rgb, _ = render_dynamic_triplet_array(points, SIGNAL_CHANNELS[encoding], dynamic)
        path = RUNS / "images" / encoding / f"task_{sample.task_id:02d}" / f"{sample.subject_id}_task_{sample.task_id:02d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(path, format="PNG", optimize=True)
        row[f"image_{encoding}"] = path.relative_to(RUNS).as_posix()
        features[encoding] = extract(rgb)
    return row, audit, features


def main() -> None:
    started = time.perf_counter()
    samples = index_samples(DATASET_ROOT, TASKS)
    print(f"{len(samples)} recordings from {len({s.subject_id for s in samples})} participants", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=N_JOBS, batch_size=4, verbose=5)(delayed(process)(sample) for sample in samples)
    rows, audits, features = zip(*results)
    metadata = pd.DataFrame(rows)
    audit = pd.DataFrame(audits)
    FEATURES.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(FEATURES / "metadata.csv", index=False)
    audit.to_csv(RUNS / "dataset_audit.csv", index=False)
    for encoding in ENCODING_ORDER:
        matrix = np.vstack([item[encoding] for item in features]).astype(np.float32)
        np.savez_compressed(FEATURES / f"{encoding}_lpq_rgb.npz", features=matrix)
    splits = build_splits(metadata, repeats=VALIDATION["repeats"], outer_folds=VALIDATION["outer_folds"],
                          inner_folds=VALIDATION["inner_folds"], master_seed=VALIDATION["master_seed"])
    text = json.dumps(splits, sort_keys=True, separators=(",", ":"))
    splits["checksum"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    save_json(splits, RUNS / "cv_splits.json")
    summary = {
        "recordings": len(metadata), "participants": int(metadata.subject_id.nunique()),
        "participants_by_label": metadata.drop_duplicates("subject_id").label.value_counts().to_dict(),
        "recordings_by_task": metadata.task_id.value_counts().sort_index().to_dict(),
        "count_mismatches": int((~audit.count_matches).sum()),
        "nonfinite": int((~audit.finite).sum()), "invalid_state": int((~audit.state_values_valid).sum()),
        "duplicate_timestamps_removed": int(audit.duplicate_timestamps_removed.sum()),
        "recordings_with_duplicates": int((audit.duplicate_timestamps_removed > 0).sum()),
        "negative_steps_after_collapse": int(audit.negative_timestamp_steps.sum()),
        "zero_steps_after_collapse": int(audit.zero_timestamp_steps.sum()),
        "no_surface_segments": int((audit.surface_segments == 0).sum()),
        "seconds": time.perf_counter() - started,
    }
    save_json({k: {str(a): b for a, b in v.items()} if isinstance(v, dict) else v for k, v in summary.items()},
              RUNS / "s1_summary.json")
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
