"""Addendum A1: frozen ImageNet ResNet18 features for rendering variants V1–V3 (GPU)."""

from __future__ import annotations

import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18

from common import ENCODING_ORDER, FEATURES, N_JOBS, RUNS, load_metadata, save_json
from pdhms_restart.lpq import load_rgb, preprocess
from pdhms_restart.transfer_features import FrozenResNet18, normalized_imagenet_tensor

CROP = {"V1": True, "V2": False, "V3": False}


def prepared(path: Path, crop: bool) -> torch.Tensor:
    rgb = load_rgb(path)
    if crop:
        rgb = preprocess(rgb, output_size=224)
    else:
        rgb = np.asarray(Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
    return normalized_imagenet_tensor(rgb)


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata()
    images = pd.read_csv(RUNS / "variants" / "images.csv", dtype={"subject_id": str})
    model = FrozenResNet18(resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)).to("cuda")
    with parallel_config(backend="loky", inner_max_num_threads=1):
        for variant, crop in CROP.items():
            for encoding in ENCODING_ORDER:
                current = images[(images.variant == variant) & (images.encoding == encoding)]
                ordered = metadata[["subject_id", "task_id"]].merge(current, on=["subject_id", "task_id"], validate="one_to_one")
                paths = [RUNS / value for value in ordered.image]
                chunks = []
                for start in range(0, len(paths), 512):
                    tensors = Parallel(n_jobs=N_JOBS)(delayed(prepared)(p, crop) for p in paths[start:start + 512])
                    chunks.append(model(torch.stack(tensors).to("cuda")).cpu().numpy())
                np.savez_compressed(FEATURES / f"{variant}__{encoding}_resnet18_imagenet1k_v1.npz",
                                    features=np.concatenate(chunks).astype(np.float32))
                print(f"{variant} {encoding} {time.perf_counter() - started:.0f}s", flush=True)
    save_json({"crop": CROP, "seconds": time.perf_counter() - started}, FEATURES / "variants_transfer_manifest.json")


if __name__ == "__main__":
    main()
