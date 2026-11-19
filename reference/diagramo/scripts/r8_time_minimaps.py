"""Addendum C (extension): more time-bearing minimap encodings and stronger frozen encoders.

Encodings (V3 geometry, 8 px). `_global` channels use the task-level ranges saved by r7; in
`_hybrid` encodings speed/pressure/altitude use per-recording p05/p95 while time stays global.

Usage: r8_time_minimaps.py --encodings SAT_global PAT_global ... --encoders vit_b_16 convnext_base ...
"""

from __future__ import annotations

import argparse
import json
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import models

from common import DATASET_ROOT, N_JOBS, RUNS, save_json
from pdhms_restart.data import load_svc
from pdhms_restart.scaled_image import render_global_variant, segment_values
from r3_minimap_encoders import MEAN, OUT, STD, load_224, recordings

ROOT = RUNS / "variants" / "V3global"
ENCODINGS = {
    "SPA_global": ("speed", "pressure", "altitude"), "SPT_global": ("speed", "pressure", "time"),
    "SAT_global": ("speed", "altitude", "time"), "PAT_global": ("pressure", "altitude", "time"),
    "TTT_global": ("time", "time", "time"), "SPT_hybrid": ("speed", "pressure", "time"),
    "PAT_hybrid": ("pressure", "altitude", "time"),
}


def encoder(name: str) -> tuple[nn.Module, int]:
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Identity(); return m, 512
    if name == "vit_b_16":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1); m.heads = nn.Identity(); return m, 768
    if name == "vit_b_16_swag":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1); m.heads = nn.Identity(); return m, 768
    if name == "vit_l_16":
        m = models.vit_l_16(weights=models.ViT_L_16_Weights.IMAGENET1K_V1); m.heads = nn.Identity(); return m, 1024
    if name == "convnext_base":
        m = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1); m.classifier[2] = nn.Identity(); return m, 1024
    if name == "swin_b":
        m = models.swin_b(weights=models.Swin_B_Weights.IMAGENET1K_V1); m.head = nn.Identity(); return m, 1024
    raise ValueError(name)


def render(row: dict, names: list[str], ranges: dict, scales: dict) -> None:
    points = None
    for name in names:
        path = ROOT / name / f"task_{row['task_id']:02d}" / f"{row['subject_id']}_task_{row['task_id']:02d}.png"
        if path.exists():
            continue
        if points is None:
            _, points = load_svc(DATASET_ROOT / row["source_path"])
        current = dict(ranges[str(row["task_id"])])
        if name.endswith("_hybrid"):
            for signal in ENCODINGS[name]:
                if signal != "time":
                    values, valid = segment_values(points, signal)
                    current[signal] = tuple(float(v) for v in np.percentile(values[valid], [5, 95])) if valid.any() else (0.0, 1.0)
        rgb = render_global_variant(points, ENCODINGS[name], current, line_width_px=8, px_per_unit=scales[row["task_id"]])
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(path, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encodings", nargs="+", required=True)
    parser.add_argument("--encoders", nargs="+", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
    rows = recordings(cohort).to_dict("records")
    ranges = json.loads((ROOT / "ranges.json").read_text())
    scales = {int(k): v for k, v in json.loads((RUNS / "variants" / "manifest.json").read_text())["px_per_mm"].items()}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(render)(row, args.encodings, ranges, scales) for row in rows)
    print(f"rendered {time.perf_counter() - started:.0f}s", flush=True)
    order = cohort[["subject_id"]].merge(pd.DataFrame({"task_id": range(1, 15)}), how="cross")
    for encoding in args.encodings:
        paths = [ROOT / encoding / f"task_{t:02d}" / f"{s}_task_{t:02d}.png" for s, t in zip(order.subject_id, order.task_id, strict=True)]
        with parallel_config(backend="loky", inner_max_num_threads=1):
            images = torch.from_numpy(np.stack(Parallel(n_jobs=N_JOBS, batch_size=16)(delayed(load_224)(p) for p in paths))).permute(0, 3, 1, 2)
        for name in args.encoders:
            target = OUT / f"minimap_V3global__{name}__{encoding}.npz"
            if target.exists():
                continue
            model, dim = encoder(name)
            model = model.eval().to("cuda").half()
            outputs = []
            with torch.inference_mode():
                step = 16 if name in ("swin_b", "vit_l_16") else 64
                for start in range(0, len(images), step):
                    batch = images[start:start + step].to("cuda").float() / 255.0
                    outputs.append(model(((batch - MEAN.to("cuda")) / STD.to("cuda")).half()).float().cpu().numpy())
            np.savez_compressed(target, features=np.concatenate(outputs).reshape(len(cohort), 14 * dim).astype(np.float32))
            print(f"{encoding} {name} {time.perf_counter() - started:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()
    save_json({"encodings": args.encodings, "encoders": args.encoders, "seconds": time.perf_counter() - started}, OUT / "r8_manifest.json")


if __name__ == "__main__":
    main()
