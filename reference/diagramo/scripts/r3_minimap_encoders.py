"""Addendum C3: V3 minimaps of the 258-child cohort embedded by five frozen ImageNet encoders.

Output per (encoder, encoding): runs/paper/minimap_V3__<encoder>__<encoding>.npz with a
(258, 14 * dim) matrix in `cohort.csv` order (task slots 1..14 concatenated).
"""

from __future__ import annotations

import json
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import models

from common import DATASET_ROOT, ENCODING_ORDER, N_JOBS, RUNS, SIGNAL_CHANNELS, save_json
from pdhms_restart.data import SOURCE_TO_SLOT, SVC_PATTERN, SVC_ROOT, load_svc
from pdhms_restart.scaled_image import render_variant

OUT = RUNS / "paper"
IMAGES = RUNS / "variants" / "V3"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def encoders() -> dict[str, tuple[nn.Module, int]]:
    resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1); resnet18.fc = nn.Identity()
    resnet50 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2); resnet50.fc = nn.Identity()
    effnet = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1); effnet.classifier = nn.Identity()
    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1); vit.heads = nn.Identity()
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1); vgg.classifier = vgg.classifier[:-1]
    return {"resnet18": (resnet18, 512), "resnet50": (resnet50, 2048), "efficientnet_b4": (effnet, 1792),
            "vit_b_16": (vit, 768), "vgg16": (vgg, 4096)}


def recordings(cohort: pd.DataFrame) -> pd.DataFrame:
    rows = []
    wanted = set(cohort.subject_id)
    for path in (DATASET_ROOT / SVC_ROOT).rglob("*.svc"):
        match = SVC_PATTERN.fullmatch(path.name)
        if match and match.group("subject") in wanted:
            rows.append({"subject_id": match.group("subject"), "task_id": SOURCE_TO_SLOT[int(match.group("task"))],
                         "source_path": path.relative_to(DATASET_ROOT).as_posix()})
    frame = pd.DataFrame(rows)
    if frame.duplicated(["subject_id", "task_id"]).any() or len(frame) != 14 * len(cohort):
        raise ValueError(f"Expected one recording per child and slot, got {len(frame)}.")
    return frame


def ensure_rendered(row: dict, scales: dict[int, float]) -> int:
    created = 0
    points = None
    for encoding in ENCODING_ORDER:
        path = IMAGES / encoding / f"task_{row['task_id']:02d}" / f"{row['subject_id']}_task_{row['task_id']:02d}.png"
        if path.exists():
            continue
        if points is None:
            _, points = load_svc(DATASET_ROOT / row["source_path"])
        signals = () if encoding == "static" else SIGNAL_CHANNELS[encoding]
        rgb, _ = render_variant(points, signals, line_width_px=8, px_per_unit=scales[row["task_id"]])
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(path, format="PNG", optimize=True)
        created += 1
    return created


def load_224(path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)


def main() -> None:
    started = time.perf_counter()
    cohort = pd.read_csv(OUT / "cohort.csv", dtype={"subject_id": str})
    table = recordings(cohort)
    scales = {int(k): v for k, v in json.loads((RUNS / "variants" / "manifest.json").read_text())["px_per_mm"].items()}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        created = sum(Parallel(n_jobs=N_JOBS)(delayed(ensure_rendered)(row, scales) for row in table.to_dict("records")))
    print(f"rendered {created} missing V3 images", flush=True)
    order = cohort[["subject_id"]].merge(pd.DataFrame({"task_id": range(1, 15)}), how="cross")
    nets = {name: (model.eval().to("cuda").half(), dim) for name, (model, dim) in encoders().items()}
    for encoding in ENCODING_ORDER:
        paths = [IMAGES / encoding / f"task_{t:02d}" / f"{s}_task_{t:02d}.png" for s, t in zip(order.subject_id, order.task_id, strict=True)]
        with parallel_config(backend="loky", inner_max_num_threads=1):
            array = np.stack(Parallel(n_jobs=N_JOBS, batch_size=16)(delayed(load_224)(p) for p in paths))
        images = torch.from_numpy(array).permute(0, 3, 1, 2)
        for name, (model, dim) in nets.items():
            outputs = []
            with torch.inference_mode():
                for start in range(0, len(images), 128):
                    batch = images[start:start + 128].to("cuda").float() / 255.0
                    batch = ((batch - MEAN.to("cuda")) / STD.to("cuda")).half()
                    outputs.append(model(batch).float().cpu().numpy())
            features = np.concatenate(outputs)
            if features.shape != (len(order), dim) or not np.isfinite(features).all():
                raise ValueError(f"Bad features {name} {encoding} {features.shape}")
            np.savez_compressed(OUT / f"minimap_V3__{name}__{encoding}.npz",
                                features=features.reshape(len(cohort), 14 * dim).astype(np.float32))
            print(f"{encoding} {name} {time.perf_counter() - started:.0f}s", flush=True)
    save_json({"rendered_missing": created, "seconds": time.perf_counter() - started}, OUT / "r3_manifest.json")


if __name__ == "__main__":
    main()
