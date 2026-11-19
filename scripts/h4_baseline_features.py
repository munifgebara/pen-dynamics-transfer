"""Step 4 — inputs for Experiment 3: kinematic attributes and frozen ResNet18 embeddings.

Two baselines the paper compares minimaps against, built on exactly the same recordings and
the same folds:

* **83 kinematic/pressure attributes** straight from `kinematic_features.py`, computed from
  the repaired recording in native device units. For a cohort without pressure the
  pressure-derived attributes are constant; that is reported, not patched.
* **Frozen ImageNet ResNet18**, 512-D global-average-pooling features of every rendered
  variant, weights `IMAGENET1K_V1` with the checkpoint digest pinned to the one the paper
  used.

    .venv/Scripts/python scripts/h4_baseline_features.py [cohort ...]
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    N_JOBS, RUNS, Cohort, load_metadata, resolve_cohorts, save_json,
)

from pdhms_restart.kinematic_features import FEATURE_NAMES, extract_kinematic_features  # noqa: E402
from pdhms_restart.transfer_features import FrozenResNet18, configure_determinism, prepared_image  # noqa: E402


WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
BATCH = 128


def kinematic_row(cohort: Cohort, sample) -> np.ndarray:
    return extract_kinematic_features(cohort.load(sample)).values


def variants(cohort: Cohort) -> list[str]:
    return [
        f"{geometry}_{encoding}"
        for geometry in ("V0", "V3")
        for encoding in cohort.encodings
    ]


def main() -> None:
    configure_determinism()
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError("ResNet18 checkpoint differs from the one used on PaHaW.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FrozenResNet18(backbone).to(device)
    print(f"frozen ResNet18 on {device}, checkpoint {digest[:12]}")

    for cohort in resolve_cohorts(sys.argv[1:]):
        started = time.perf_counter()
        metadata = load_metadata(cohort)
        samples = cohort.reader.index_samples(cohort.root, list(cohort.tasks))
        order = {(s.subject_id, int(s.task_id)): s for s in samples}
        ordered = [order[(row.subject_id, int(row.task_id))] for row in metadata.itertuples()]

        with parallel_config(backend="loky", inner_max_num_threads=1):
            rows = Parallel(n_jobs=N_JOBS, batch_size=4)(
                delayed(kinematic_row)(cohort, sample) for sample in ordered
            )
        matrix = np.vstack(rows)
        if matrix.shape != (len(metadata), len(FEATURE_NAMES)) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid kinematic matrix {matrix.shape}.")
        constant = [
            FEATURE_NAMES[index]
            for index in range(matrix.shape[1])
            if np.ptp(matrix[:, index]) == 0.0
        ]
        np.savez_compressed(cohort.features_dir() / "kinematic.npz", features=matrix)
        print(f"{cohort.name}: kinematic {matrix.shape}, {len(constant)} constant attributes")

        for variant in variants(cohort):
            paths = [RUNS / value for value in metadata[f"image_{variant}"]]
            chunks = []
            with parallel_config(backend="loky", inner_max_num_threads=1):
                for start in range(0, len(paths), BATCH):
                    tensors = Parallel(n_jobs=N_JOBS)(
                        delayed(lambda p: prepared_image(p)[0])(path)
                        for path in paths[start : start + BATCH]
                    )
                    batch = torch.stack(tensors).to(device)
                    chunks.append(model(batch).cpu().numpy())
            features = np.concatenate(chunks).astype(np.float32)
            np.savez_compressed(
                cohort.features_dir() / f"{variant}_resnet18.npz", features=features
            )
        print(f"{cohort.name}: ResNet18 for {len(variants(cohort))} variants, 512-D")

        save_json(
            {
                "cohort": cohort.name,
                "kinematic_shape": list(matrix.shape),
                "constant_kinematic_attributes": constant,
                "weights_sha256": digest,
                "device": device,
                "seconds": round(time.perf_counter() - started, 1),
            },
            cohort.features_dir() / "baseline_manifest.json",
        )


if __name__ == "__main__":
    main()
