"""Addendum E: Diaz et al. (2019) images, three representations and VGG16 block5_pool features.

Outputs runs/diaz/: cohort.csv (72 participants), features_<variant>.npz with a
(72, 8, 24576) float32 tensor, and example PNGs.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import torch
from torchvision import models

from common import N_JOBS, RUNS, save_json
from p1_pahaw_features import index, load_points

OUT = RUNS / "diaz"
VARIANTS = ("static", "velocity", "velocity_inair")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def image(points: np.ndarray, variant: str) -> np.ndarray:
    """432 x 288 grayscale image as uint8."""

    x = points[:, 1] - points[:, 1].min()
    y = points[:, 0] - points[:, 0].mean()
    surface = points[:, 3] > 0
    fig = plt.figure(figsize=(4.32, 2.88), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    if variant == "static":
        breaks = np.flatnonzero(np.diff(surface.astype(int)) != 0) + 1
        for start, stop in zip(np.r_[0, breaks], np.r_[breaks, len(points)], strict=True):
            if surface[start]:
                ax.plot(x[start:stop], y[start:stop], color="black", linewidth=1)
        ax.set_xlim(*_limits(x)); ax.set_ylim(*_limits(y))
    else:
        keep = surface if variant == "velocity" else np.ones(len(points), dtype=bool)
        colours = np.where(surface[keep], 0.0, 128 / 255)
        ax.scatter(x[keep], y[keep], s=3, c=np.repeat(colours[:, None], 3, axis=1), marker="o", linewidths=0)
        ax.set_xlim(*_limits(x[keep])); ax.set_ylim(*_limits(y[keep]))
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("L"), dtype=np.uint8)


def _limits(values: np.ndarray) -> tuple[float, float]:
    low, high = float(values.min()), float(values.max())
    pad = 0.05 * (high - low if high > low else 1.0)
    return low - pad, high + pad


def representations(gray: np.ndarray) -> list[np.ndarray]:
    raw = gray.astype(np.float32)
    residual = ndimage.median_filter(raw, size=3) - raw
    edges = np.hypot(ndimage.sobel(raw, axis=1), ndimage.sobel(raw, axis=0))

    def rescale(a: np.ndarray) -> np.ndarray:
        span = a.max() - a.min()
        return np.zeros_like(a, dtype=np.uint8) if span == 0 else ((a - a.min()) / span * 255).astype(np.uint8)

    return [gray, rescale(residual), rescale(edges)]


def prepare(row: dict) -> dict:
    points = load_points(Path(row["source_path"]))
    out = {}
    for variant in VARIANTS:
        reps = representations(image(points, variant))
        out[variant] = np.stack([np.asarray(Image.fromarray(r).resize((150, 150), Image.Resampling.BILINEAR)) for r in reps])
        if row["subject_id"] in ("00001", "00002") and row["task_id"] in (1, 8):
            for name, r in zip(("raw", "residual", "edges"), reps, strict=True):
                path = OUT / "examples" / f"{row['subject_id']}_T{row['task_id']}_{variant}_{name}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(r).save(path)
    return out


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = index()
    complete = metadata.groupby("subject_id").task_id.nunique()
    keep = sorted(complete[complete == 8].index)
    metadata = metadata[metadata.subject_id.isin(keep)].sort_values(["subject_id", "task_id"]).reset_index(drop=True)
    cohort = metadata.drop_duplicates("subject_id")[["subject_id", "label"]].reset_index(drop=True)
    cohort.to_csv(OUT / "cohort.csv", index=False)
    print(f"{len(cohort)} participants {cohort.label.value_counts().to_dict()}", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        prepared = Parallel(n_jobs=N_JOBS, batch_size=2)(delayed(prepare)(row) for row in metadata.to_dict("records"))
    print(f"images {time.perf_counter() - started:.0f}s", flush=True)
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.eval().to("cuda")
    for variant in VARIANTS:
        stack = np.stack([p[variant] for p in prepared])  # (576, 3 reps, 150, 150)
        feats = []
        with torch.inference_mode():
            for rep in range(3):
                gray = torch.from_numpy(stack[:, rep]).float().div(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
                out = []
                for start in range(0, len(gray), 64):
                    batch = ((gray[start:start + 64].to("cuda") - MEAN.to("cuda")) / STD.to("cuda"))
                    out.append(vgg(batch).flatten(1).cpu().numpy())
                feats.append(np.concatenate(out))
        tensor = np.concatenate(feats, axis=1).reshape(len(cohort), 8, -1).astype(np.float32)
        if tensor.shape[2] != 24576:
            raise ValueError(tensor.shape)
        np.savez_compressed(OUT / f"features_{variant}.npz", features=tensor)
        print(f"{variant} {tensor.shape} {time.perf_counter() - started:.0f}s", flush=True)
    save_json({"participants": len(cohort), "seconds": time.perf_counter() - started}, OUT / "d1_manifest.json")


if __name__ == "__main__":
    main()
