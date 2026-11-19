"""E2 inputs: LPQ features of spatial-control minimaps (8 dynamic encodings x 2 controls x 3 seeds)."""

from __future__ import annotations

import time

from joblib import Parallel, delayed, parallel_config
import numpy as np

from common import (DATASET_ROOT, ENCODING_ORDER, FEATURES, N_JOBS, SIGNAL_CHANNELS, load_lpq, load_metadata,
                    save_json)
from pdhms_restart.data import load_svc
from pdhms_restart.dynamic_image import DynamicRenderConfig
from pdhms_restart.lpq import extract
from pdhms_restart.spatial_controls import render_spatial_control_array

METHODS = ["circular_shift", "joint_permutation"]
SEEDS = [20260909, 20260910, 20260911]
DYNAMIC = ENCODING_ORDER[1:]


def process(source_path: str, check_identity: bool) -> tuple[dict, dict]:
    _, points = load_svc(DATASET_ROOT / source_path)
    config = DynamicRenderConfig()
    features, checks = {}, {}
    for encoding in DYNAMIC:
        signals = SIGNAL_CHANNELS[encoding]
        if check_identity:
            identity, _ = render_spatial_control_array(points, signals, config, control="identity",
                                                       record_key=source_path, seed=SEEDS[0])
            checks[encoding] = extract(identity)
        for method in METHODS:
            for seed in SEEDS:
                rgb, diagnostics = render_spatial_control_array(points, signals, config, control=method,
                                                                record_key=source_path, seed=seed)
                summary = diagnostics.summary()
                if not (summary["surface_mask_preserved"] and summary["joint_vectors_preserved_per_stroke"]):
                    raise AssertionError(f"Spatial invariant failed: {source_path} {encoding} {method}")
                features[(encoding, method, seed)] = extract(rgb)
    return features, checks


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata()
    paths = metadata.source_path.tolist()
    identity_rows = set(range(0, len(paths), 97))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=N_JOBS, batch_size=2, verbose=5)(
            delayed(process)(path, index in identity_rows) for index, path in enumerate(paths))
    mismatches = 0
    originals = {encoding: load_lpq(encoding) for encoding in DYNAMIC}
    for index, (_, checks) in enumerate(results):
        for encoding, vector in checks.items():
            mismatches += int(not np.array_equal(vector.astype(np.float64), originals[encoding][index]))
    for encoding in DYNAMIC:
        for method in METHODS:
            for seed in SEEDS:
                matrix = np.vstack([features[(encoding, method, seed)] for features, _ in results]).astype(np.float32)
                np.savez_compressed(FEATURES / f"{encoding}__{method}__seed{seed}_lpq_rgb.npz", features=matrix)
    save_json({"identity_checked_rows": len(identity_rows), "identity_mismatches": mismatches,
               "seconds": time.perf_counter() - started}, FEATURES / "controls_manifest.json")
    print(f"identity mismatches: {mismatches} over {len(identity_rows)} rows x 8 encodings", flush=True)
    if mismatches:
        raise AssertionError("Identity control differs from the original minimap features.")


if __name__ == "__main__":
    main()
