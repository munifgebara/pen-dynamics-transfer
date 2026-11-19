"""Addendum A1: render V1 (fit, 8 px), V2 (fixed scale, 4 px) and V3 (fixed scale, 8 px) minimaps."""

from __future__ import annotations

import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image

from common import DATASET_ROOT, ENCODING_ORDER, N_JOBS, RUNS, SIGNAL_CHANNELS, load_metadata, save_json
from pdhms_restart.data import load_svc
from pdhms_restart.scaled_image import render_variant

VARIANTS = {"V1": (8, False), "V2": (4, True), "V3": (8, True)}
OUT = RUNS / "variants"


def task_scales(metadata: pd.DataFrame) -> dict[int, float]:
    inventory = pd.read_csv(RUNS / "inventory_raw.csv")
    inventory["source_path"] = [f"data/raw_data/handwriting_data/data_SVC/{i}/{i}_TSK{t}(TA)-{n}_{v}.svc"
                                for i, t, n, v in zip(inventory.id, inventory.task, inventory.name, inventory.v, strict=True)]
    merged = metadata.merge(inventory[["source_path", "w", "h"]], on="source_path", validate="one_to_one")
    if len(merged) != len(metadata):
        raise ValueError("Inventory does not cover every recording.")
    extent = merged[["w", "h"]].max(axis=1)
    return {int(task): 472.0 / float(np.percentile(extent[merged.task_id == task], 99)) for task in sorted(merged.task_id.unique())}


def process(row: dict, scales: dict[int, float], check: bool) -> tuple[list[dict], bool | None]:
    _, points = load_svc(DATASET_ROOT / row["source_path"])
    records, identical = [], None
    if check:
        rgb, _ = render_variant(points, SIGNAL_CHANNELS["speed_altitude_azimuth"], line_width_px=4, px_per_unit=None)
        with Image.open(RUNS / row["image_speed_altitude_azimuth"]) as original:
            identical = bool(np.array_equal(rgb, np.asarray(original.convert("RGB"))))
    for variant, (width, fixed) in VARIANTS.items():
        for encoding in ENCODING_ORDER:
            signals = () if encoding == "static" else SIGNAL_CHANNELS[encoding]
            rgb, clipped = render_variant(points, signals, line_width_px=width,
                                          px_per_unit=scales[row["task_id"]] if fixed else None)
            path = OUT / variant / encoding / f"task_{row['task_id']:02d}" / f"{row['subject_id']}_task_{row['task_id']:02d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb, mode="RGB").save(path, format="PNG", optimize=True)
            records.append({"variant": variant, "encoding": encoding, "subject_id": row["subject_id"],
                            "task_id": row["task_id"], "image": path.relative_to(RUNS).as_posix(), "clipped": clipped})
    return records, identical


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata()
    scales = task_scales(metadata)
    rows = metadata.to_dict(orient="records")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=N_JOBS, batch_size=2, verbose=5)(
            delayed(process)(row, scales, index % 97 == 0) for index, row in enumerate(rows))
    images = pd.DataFrame([record for records, _ in results for record in records])
    images.to_csv(OUT / "images.csv", index=False)
    checks = [value for _, value in results if value is not None]
    clipped = images[images.variant == "V2"].groupby("task_id").clipped.agg(["mean", lambda s: (s > 0).mean()])
    save_json({"px_per_mm": scales, "identity_checks": len(checks), "identity_equal": int(sum(checks)),
               "clipped_point_fraction_by_task": clipped["mean"].to_dict(),
               "recordings_with_clipping_by_task": clipped.iloc[:, 1].to_dict(),
               "seconds": time.perf_counter() - started}, OUT / "manifest.json")
    print(f"identity {sum(checks)}/{len(checks)}; scales {scales}", flush=True)
    print(clipped.round(4).to_string(), flush=True)
    if sum(checks) != len(checks):
        raise AssertionError("render_variant does not reproduce the original minimaps.")


if __name__ == "__main__":
    main()
