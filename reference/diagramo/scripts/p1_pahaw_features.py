"""Addendum D: PaHaW inputs — reference pipelines (unchanged renderers) and PAT_global minimaps.

Outputs in runs/pahaw/: metadata.csv (597 rows, task/subject order), cv_splits.json,
selection_plan.json, lpq_<encoding>.npz (9 original encodings + PAT_global), resnet18_<encoding>.npz
(9 original encodings, paper preprocessing), kinematic83.npz, vit_b_16_PAT_global.npz,
resnet18_PAT_global.npz. Labels: PD → HD (positive), H → TD, so the shared code needs no change.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import openpyxl
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import models

from common import ENCODING_ORDER, N_JOBS, RUNS, SIGNAL_CHANNELS, save_json
from pdhms_restart.dynamic_image import DynamicRenderConfig, render_dynamic_array, render_dynamic_triplet_array
from pdhms_restart.evaluation import build_splits
from pdhms_restart.kinematic_features import extract_kinematic_features
from pdhms_restart.lpq import extract, preprocess
from pdhms_restart.nested_selection import build_selection_plan
from pdhms_restart.scaled_image import GLOBAL_SIGNALS, render_global_variant, segment_values
from pdhms_restart.static_image import StaticRenderConfig, render_static_array
from pdhms_restart.transfer_features import normalized_imagenet_tensor

PAHAW = Path(r"C:\Users\munif\Searches\datasets\PaHaW")
OUT = RUNS / "pahaw"
PATTERN = re.compile(r"^(?P<subject>\d+)__(?P<task>\d+)_(?P<repetition>\d+)\.svc$")
PAT = ("pressure", "altitude", "time")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_points(path: Path) -> np.ndarray:
    """PaHaW SVC already uses the internal convention (y, x, ms, state, tenths of degree, altitude, pressure)."""

    points = np.loadtxt(path, dtype=np.float64, skiprows=1, ndmin=2)
    if points.shape[1] != 7:
        raise ValueError(path)
    return points


def index() -> pd.DataFrame:
    workbook = openpyxl.load_workbook(PAHAW / "PaHaW_files" / "corpus_PaHaW.xlsx", read_only=True, data_only=True)
    rows = list(workbook.active.values)
    header = list(rows[0])
    labels = {f"{int(r[header.index('ID')]):05d}": {"PD": "HD", "H": "TD"}[str(r[header.index("Disease")]).strip()]
              for r in rows[1:] if r[0] is not None}
    records = []
    for path in (PAHAW / "PaHaW_public").rglob("*.svc"):
        m = PATTERN.fullmatch(path.name)
        subject = f"{int(m['subject']):05d}"
        records.append({"subject_id": subject, "task_id": int(m["task"]), "repetition_id": int(m["repetition"]),
                        "label": labels[subject], "source_path": str(path)})
    return pd.DataFrame(records).sort_values(["task_id", "subject_id", "repetition_id"]).reset_index(drop=True)


def reference_row(row: dict) -> dict:
    points = load_points(Path(row["source_path"]))
    dynamic = DynamicRenderConfig()
    images = {}
    for encoding in ENCODING_ORDER:
        if encoding == "static":
            rgb = render_static_array(points, StaticRenderConfig())
        elif len(SIGNAL_CHANNELS[encoding]) == 1:
            rgb, _ = render_dynamic_array(points, SIGNAL_CHANNELS[encoding][0], dynamic)
        else:
            rgb, _ = render_dynamic_triplet_array(points, SIGNAL_CHANNELS[encoding], dynamic)
        images[encoding] = rgb
    return {"lpq": {e: extract(rgb) for e, rgb in images.items()},
            "resnet_input": {e: preprocess(rgb, output_size=224) for e, rgb in images.items()},
            "kinematic": extract_kinematic_features(points).values}


def sample_ranges(row: dict) -> dict:
    points = load_points(Path(row["source_path"]))
    surface = points[:, 3] > 0
    out = {"task_id": row["task_id"], "extent": float(max(np.ptp(points[surface, 1]), np.ptp(points[surface, 0])))}
    for signal in GLOBAL_SIGNALS:
        values, valid = segment_values(points, signal)
        out[signal] = values[valid]
    return out


def pat_row(row: dict, ranges: dict, scales: dict) -> dict:
    points = load_points(Path(row["source_path"]))
    rgb = render_global_variant(points, PAT, ranges[row["task_id"]], line_width_px=8, px_per_unit=scales[row["task_id"]])
    path = OUT / "images" / "PAT_global" / f"task_{row['task_id']}" / f"{row['subject_id']}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    return {"lpq": extract(rgb), "input": np.asarray(Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)}


def embed(model: nn.Module, batches: np.ndarray, imagenet_tensor: bool) -> np.ndarray:
    model = model.eval().to("cuda")
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(batches), 64):
            chunk = batches[start:start + 64]
            if imagenet_tensor:
                tensor = torch.stack([normalized_imagenet_tensor(img) for img in chunk]).to("cuda")
            else:
                tensor = ((torch.from_numpy(chunk).permute(0, 3, 1, 2).to("cuda").float() / 255.0) - MEAN.to("cuda")) / STD.to("cuda")
            outputs.append(model(tensor).float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float32)


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = index()
    if len(metadata) != 597 or metadata.subject_id.nunique() != 75:
        raise ValueError("Expected 597 recordings from 75 participants.")
    metadata.to_csv(OUT / "metadata.csv", index=False)
    splits = build_splits(metadata, repeats=5, outer_folds=5, inner_folds=3, master_seed=20260907)
    splits["checksum"] = hashlib.sha256(json.dumps(splits, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    save_json(splits, OUT / "cv_splits.json")
    plan = build_selection_plan(metadata, splits, {"validation": {"master_seed": 20260908, "meta_folds": 3, "tuning_folds": 3}})
    save_json(plan, OUT / "selection_plan.json")
    rows = metadata.to_dict("records")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        references = Parallel(n_jobs=N_JOBS)(delayed(reference_row)(row) for row in rows)
    for encoding in ENCODING_ORDER:
        np.savez_compressed(OUT / f"lpq_{encoding}.npz", features=np.vstack([r["lpq"][encoding] for r in references]))
    np.savez_compressed(OUT / "kinematic83.npz", features=np.vstack([r["kinematic"] for r in references]))
    print(f"reference inputs {time.perf_counter() - started:.0f}s", flush=True)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        samples = Parallel(n_jobs=N_JOBS)(delayed(sample_ranges)(row) for row in rows)
    ranges, scales = {}, {}
    for task in range(1, 9):
        current = [s for s in samples if s["task_id"] == task]
        scales[task] = 472.0 / float(np.percentile([s["extent"] for s in current], 99))
        ranges[task] = {signal: tuple(float(v) for v in np.percentile(np.concatenate([s[signal] for s in current]), [5, 95]))
                        for signal in GLOBAL_SIGNALS}
    save_json({"px_per_unit": scales, "ranges": {str(k): v for k, v in ranges.items()}}, OUT / "pat_global_manifest.json")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        pat = Parallel(n_jobs=N_JOBS)(delayed(pat_row)(row, ranges, scales) for row in rows)
    np.savez_compressed(OUT / "lpq_PAT_global.npz", features=np.vstack([p["lpq"] for p in pat]))
    print(f"PAT_global rendered {time.perf_counter() - started:.0f}s", flush=True)

    resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1); resnet18.fc = nn.Identity()
    for encoding in ENCODING_ORDER:
        np.savez_compressed(OUT / f"resnet18_{encoding}.npz",
                            features=embed(resnet18, np.stack([r["resnet_input"][encoding] for r in references]), True))
    pat_inputs = np.stack([p["input"] for p in pat])
    np.savez_compressed(OUT / "resnet18_PAT_global.npz", features=embed(resnet18, pat_inputs, False))
    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1); vit.heads = nn.Identity()
    np.savez_compressed(OUT / "vit_b_16_PAT_global.npz", features=embed(vit, pat_inputs, False))
    save_json({"recordings": len(metadata), "split_checksum": splits["checksum"], "seconds": time.perf_counter() - started},
              OUT / "p1_manifest.json")
    print(f"done {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
