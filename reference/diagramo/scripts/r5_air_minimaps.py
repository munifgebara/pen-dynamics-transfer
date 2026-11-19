"""Addendum C (extension): fixed-scale minimaps that include the in-air trajectory, five encoders."""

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
from pdhms_restart.scaled_image import render_air_variant
from r3_minimap_encoders import MEAN, OUT, STD, encoders, load_224, recordings

IMAGES = RUNS / "variants" / "V3air" / "air_order_pressure"


def render(row: dict, scales: dict[int, float]) -> None:
    path = IMAGES / f"task_{row['task_id']:02d}" / f"{row['subject_id']}_task_{row['task_id']:02d}.png"
    if path.exists():
        return
    _, points = load_svc(DATASET_ROOT / row["source_path"])
    rgb = render_air_variant(points, contact_width_px=8, air_width_px=3, px_per_unit=scales[row["task_id"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG", optimize=True)


def main() -> None:
    started = time.perf_counter()
    cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
    scales = {int(k): v for k, v in json.loads((RUNS / "variants" / "manifest.json").read_text())["px_per_mm"].items()}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(render)(row, scales) for row in recordings(cohort).to_dict("records"))
    print(f"rendered {time.perf_counter() - started:.0f}s", flush=True)
    order = cohort[["subject_id"]].merge(pd.DataFrame({"task_id": range(1, 15)}), how="cross")
    paths = [IMAGES / f"task_{t:02d}" / f"{s}_task_{t:02d}.png" for s, t in zip(order.subject_id, order.task_id, strict=True)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        images = torch.from_numpy(np.stack(Parallel(n_jobs=N_JOBS, batch_size=16)(delayed(load_224)(p) for p in paths))).permute(0, 3, 1, 2)
    for name, (model, dim) in encoders().items():
        model = model.eval().to("cuda").half()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(images), 128):
                batch = images[start:start + 128].to("cuda").float() / 255.0
                outputs.append(model(((batch - MEAN.to("cuda")) / STD.to("cuda")).half()).float().cpu().numpy())
        features = np.concatenate(outputs)
        np.savez_compressed(OUT / f"minimap_V3air__{name}__air_order_pressure.npz",
                            features=features.reshape(len(cohort), 14 * dim).astype(np.float32))
        print(f"{name} {time.perf_counter() - started:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    save_json({"seconds": time.perf_counter() - started}, OUT / "r5_manifest.json")


if __name__ == "__main__":
    main()
