"""Addendum C of the DiaGraMo protocol - the spatial controls described by the frozen ResNet18.

The one experiment the study names as missing. The whole minimap margin on the DiaGraMo writing
slots belongs to the ResNet18 arm, and the spatial controls existed only for LPQ, which has no
gain anywhere in this cohort. So the margin that made H1 and H2 fail had no localisation test at
all. This runs it.

Nothing about the controls changes: the same renderer, the same control seeds, hence the same
rasters the LPQ controls were computed on. What changes is the descriptor - the frozen ImageNet
ResNet18 of `h4_baseline_features.py`, same pinned checkpoint, same 224-pixel preparation, same
512-D global-average-pooling output - and with it the model grid, which is the L2 logistic head
that the `resnet18_selected` arm uses.

Four arms per task set, so that every comparison the hypothesis needs is inside one run:
`resnet18_static`, `resnet18_selected`, and the two controls. Screening splits, because the LPQ
controls are on screening splits and the comparison that matters is with them; Addendum C declares
in advance when a confirmation run follows.

H4 predicts the controls cost more than +0.03 on `writing` and fall back to the static baseline.
H5 predicts they cost about zero there, because neither control changes how much ink a child put
on the page. Both were registered before this ran.

    .venv/Scripts/python scripts/x7_diagramo_resnet_controls.py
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
    COHORTS, CONTROL_SEEDS, DIAGRAMO_TASK_SETS, ENCODING_SIGNALS, N_JOBS, Cohort, load_metadata,
)
from h5_competitive import run as competitive_run  # noqa: E402

from pdhms_restart.dynamic_image import DynamicRenderConfig  # noqa: E402
from pdhms_restart.lpq import preprocess  # noqa: E402
from pdhms_restart.spatial_controls import render_spatial_control_array  # noqa: E402
from pdhms_restart.transfer_features import (  # noqa: E402
    FEATURE_DIMENSION, IMAGE_SIZE, FrozenResNet18, configure_determinism,
    normalized_imagenet_tensor,
)


#: The checkpoint digest `h4_baseline_features.py` pins, repeated so a drifting cache is caught
#: here too rather than silently producing features from different weights.
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
BATCH = 128
CONTROLS = ("circular_shift", "joint_permutation")
ARMS = (
    "resnet18_static",
    "resnet18_selected",
    "resnet18_circular_shift",
    "resnet18_joint_permutation",
)


def control_tensor(cohort: Cohort, sample, encoding: str, control: str) -> torch.Tensor:
    """Render one control raster and prepare it exactly as the authentic images were prepared."""

    points = cohort.load(sample)
    record_key = sample.path.relative_to(cohort.root).as_posix() + f"#t{sample.task_id}"
    raster, _ = render_spatial_control_array(
        points,
        ENCODING_SIGNALS[encoding],
        DynamicRenderConfig(),
        control=control,
        record_key=record_key,
        seed=CONTROL_SEEDS[control],
    )
    return normalized_imagenet_tensor(preprocess(raster, output_size=IMAGE_SIZE))


def ordered_samples(cohort: Cohort) -> tuple[list, int]:
    """Samples in metadata row order, so a feature matrix lines up with the labels."""

    metadata = load_metadata(cohort)
    samples = cohort.reader.index_samples(cohort.root, list(cohort.tasks))
    index = {(item.subject_id, int(item.task_id)): item for item in samples}
    ordered = [index[(row.subject_id, int(row.task_id))] for row in metadata.itertuples()]
    return ordered, len(metadata)


def build_features(cohort: Cohort, model: FrozenResNet18, device: str) -> None:
    """512-D features for every dynamic encoding under both controls, cached on disk."""

    ordered, rows = ordered_samples(cohort)
    dynamic = [name for name in cohort.encodings if ENCODING_SIGNALS[name]]
    for control in CONTROLS:
        for encoding in dynamic:
            target = cohort.features_dir() / f"{control}_{encoding}_resnet18.npz"
            if target.exists():
                print(f"  {control}/{encoding}: already present, skipped")
                continue
            started = time.perf_counter()
            chunks = []
            with parallel_config(backend="loky", inner_max_num_threads=1):
                for start in range(0, len(ordered), BATCH):
                    tensors = Parallel(n_jobs=N_JOBS)(
                        delayed(control_tensor)(cohort, sample, encoding, control)
                        for sample in ordered[start : start + BATCH]
                    )
                    chunks.append(model(torch.stack(tensors).to(device)).cpu().numpy())
            features = np.concatenate(chunks).astype(np.float32)
            if features.shape != (rows, FEATURE_DIMENSION) or not np.isfinite(features).all():
                raise ValueError(f"Invalid control features {features.shape} for {target.name}.")
            np.savez_compressed(target, features=features)
            print(
                f"  {control}/{encoding}: {features.shape} in "
                f"{time.perf_counter() - started:.0f}s"
            )


def main() -> None:
    configure_determinism()
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError("ResNet18 checkpoint differs from the one every other arm used.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FrozenResNet18(backbone).to(device)

    cohort = COHORTS["diagramo"]
    print(f"=== {cohort.name}: Addendum C, frozen ResNet18 on {device}, {digest[:12]}")
    build_features(cohort, model, device)

    for name, slots in DIAGRAMO_TASK_SETS.items():
        competitive_run(cohort, "screening", f"e5_resnet_controls_{name}", ARMS, task_subset=slots)


if __name__ == "__main__":
    main()
