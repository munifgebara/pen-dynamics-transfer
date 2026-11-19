"""Addendum C (extension): minimaps with task-level colour ranges (absolute dynamics) and elapsed time.

Ranges are p05/p95 of each signal over all cohort recordings of the task (labels never used).
Encodings: SPA_global (speed, pressure, altitude) and SPT_global (speed, pressure, elapsed time).
"""

from __future__ import annotations

import json
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image
import torch

from common import DATASET_ROOT, N_JOBS, RUNS, save_json
from pdhms_restart.data import load_svc
from pdhms_restart.scaled_image import GLOBAL_SIGNALS, render_global_variant, segment_values
from r3_minimap_encoders import MEAN, OUT, STD, encoders, load_224, recordings

ENCODINGS = {"SPA_global": ("speed", "pressure", "altitude"), "SPT_global": ("speed", "pressure", "time")}
ROOT = RUNS / "variants" / "V3global"


def sample_values(row: dict) -> dict:
    _, points = load_svc(DATASET_ROOT / row["source_path"])
    rng = np.random.default_rng(abs(hash(row["source_path"])) % 2**32)
    out = {"task_id": row["task_id"]}
    for signal in GLOBAL_SIGNALS:
        values, valid = segment_values(points, signal)
        values = values[valid]
        out[signal] = values[rng.choice(len(values), size=min(len(values), 3000), replace=False)] if len(values) else values
    return out


def render(row: dict, ranges: dict, scales: dict) -> None:
    points = None
    for name, signals in ENCODINGS.items():
        path = ROOT / name / f"task_{row['task_id']:02d}" / f"{row['subject_id']}_task_{row['task_id']:02d}.png"
        if path.exists():
            continue
        if points is None:
            _, points = load_svc(DATASET_ROOT / row["source_path"])
        rgb = render_global_variant(points, signals, ranges[row["task_id"]], line_width_px=8, px_per_unit=scales[row["task_id"]])
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(path, format="PNG", optimize=True)


def main() -> None:
    started = time.perf_counter()
    cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
    rows = recordings(cohort).to_dict("records")
    scales = {int(k): v for k, v in json.loads((RUNS / "variants" / "manifest.json").read_text())["px_per_mm"].items()}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        samples = Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(sample_values)(row) for row in rows)
    ranges = {}
    for task in range(1, 15):
        current = [s for s in samples if s["task_id"] == task]
        ranges[task] = {signal: tuple(float(v) for v in np.percentile(np.concatenate([s[signal] for s in current]), [5, 95]))
                        for signal in GLOBAL_SIGNALS}
    save_json({str(k): v for k, v in ranges.items()}, ROOT / "ranges.json")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(render)(row, ranges, scales) for row in rows)
    print(f"rendered {time.perf_counter() - started:.0f}s", flush=True)
    order = cohort[["subject_id"]].merge(pd.DataFrame({"task_id": range(1, 15)}), how="cross")
    nets = {name: net for name, net in encoders().items() if name in ("resnet18", "vit_b_16", "efficientnet_b4")}
    for encoding in ENCODINGS:
        paths = [ROOT / encoding / f"task_{t:02d}" / f"{s}_task_{t:02d}.png" for s, t in zip(order.subject_id, order.task_id, strict=True)]
        with parallel_config(backend="loky", inner_max_num_threads=1):
            images = torch.from_numpy(np.stack(Parallel(n_jobs=N_JOBS, batch_size=16)(delayed(load_224)(p) for p in paths))).permute(0, 3, 1, 2)
        for name, (model, dim) in nets.items():
            model = model.eval().to("cuda").half()
            outputs = []
            with torch.inference_mode():
                for start in range(0, len(images), 128):
                    batch = images[start:start + 128].to("cuda").float() / 255.0
                    outputs.append(model(((batch - MEAN.to("cuda")) / STD.to("cuda")).half()).float().cpu().numpy())
            np.savez_compressed(OUT / f"minimap_V3global__{name}__{encoding}.npz",
                                features=np.concatenate(outputs).reshape(len(cohort), 14 * dim).astype(np.float32))
            print(f"{encoding} {name} {time.perf_counter() - started:.0f}s", flush=True)
    save_json({"seconds": time.perf_counter() - started}, OUT / "r7_manifest.json")


if __name__ == "__main__":
    main()
