"""E3 inputs: 83 kinematic/pressure features and frozen ImageNet ResNet18 features (GPU)."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from joblib import Parallel, delayed, parallel_config
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

from common import DATASET_ROOT, ENCODING_ORDER, FEATURES, N_JOBS, RUNS, load_metadata, save_json
from pdhms_restart.data import load_svc
from pdhms_restart.kinematic_features import FEATURE_NAMES, extract_kinematic_features
from pdhms_restart.transfer_features import FrozenResNet18, prepared_image

WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def kinematic(source_path: str) -> np.ndarray:
    _, points = load_svc(DATASET_ROOT / source_path)
    return extract_kinematic_features(points).values


def load_image(path: Path) -> torch.Tensor:
    return prepared_image(path)[0]


def main() -> None:
    started = time.perf_counter()
    metadata = load_metadata()
    with parallel_config(backend="loky", inner_max_num_threads=1):
        rows = Parallel(n_jobs=N_JOBS, batch_size=4)(delayed(kinematic)(path) for path in metadata.source_path)
    matrix = np.vstack(rows)
    if matrix.shape != (len(metadata), len(FEATURE_NAMES)) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid kinematic matrix {matrix.shape}.")
    np.savez_compressed(FEATURES / "kinematic_features.npz", features=matrix)
    print(f"kinematic {matrix.shape} {time.perf_counter() - started:.0f}s", flush=True)

    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError("ResNet18 checkpoint differs from the one used on PaHaW.")
    model = FrozenResNet18(backbone).to("cuda")
    for encoding in ENCODING_ORDER:
        paths = [RUNS / value for value in metadata[f"image_{encoding}"]]
        chunks = []
        with parallel_config(backend="loky", inner_max_num_threads=1):
            for start in range(0, len(paths), 256):
                tensors = Parallel(n_jobs=N_JOBS)(delayed(load_image)(p) for p in paths[start:start + 256])
                batch = torch.stack(tensors).to("cuda")
                chunks.append(model(batch).cpu().numpy())
        features = np.concatenate(chunks).astype(np.float32)
        np.savez_compressed(FEATURES / f"{encoding}_resnet18_imagenet1k_v1.npz", features=features)
        print(f"transfer {encoding} {features.shape} {time.perf_counter() - started:.0f}s", flush=True)
    save_json({"kinematic_shape": list(matrix.shape), "weights_sha256": digest,
               "seconds": time.perf_counter() - started}, FEATURES / "kinematic_transfer_manifest.json")


if __name__ == "__main__":
    main()
