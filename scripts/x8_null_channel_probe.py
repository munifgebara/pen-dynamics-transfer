"""Addendum E, N1 - the null-channel probe.

The spatial controls shift and permute the *real* signal, so they test whether the gain is
positional. They cannot test whether it is informational: both the authentic and the controlled
images still carry the real values, so a descriptor that responds to colour variation rather than
to its content scores the same on all of them.

This paints a channel that contains nothing about the writer and changes nothing else - same
geometry, same contact rule, same within-recording percentile normalisation, same channel range,
same descriptor, same folds, same statistics. Three nulls bracket smoothness:

* ``index``      - acquisition order as a ramp. The weakest null: still encodes parameterisation.
* ``noise_ar1``  - AR(1) matched to that recording's own lag-1 autocorrelation. Inherits exactly
                   one scalar from the recording and nothing else.
* ``noise_white``- the same with autocorrelation zero. No information, maximal frequency.

H6 says every null sits at its descriptor's static baseline within +/-0.03. H7 says a null recovers
at least half the within-descriptor gain, in which case the gain is not evidence about pen
dynamics. Both were registered, with their directions, before this ran.

The frozen renderer is not modified. The null is written into the signal column that the renderer
passes through untransformed, so a synthetic channel takes the identical path a real one takes, and
the script asserts that at startup by reproducing a stored feature row exactly.

    .venv/Scripts/python scripts/x8_null_channel_probe.py [cohort ...]
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    ENCODING_SIGNALS, N_JOBS, Cohort, load_features, load_metadata, resolve_cohorts, save_json,
)
from h5_competitive import run as competitive_run  # noqa: E402

from pdhms_restart.dynamic_image import DynamicRenderConfig, surface_segment_signal  # noqa: E402
from pdhms_restart.lpq import extract, preprocess  # noqa: E402
from pdhms_restart.spatial_controls import render_spatial_control_array  # noqa: E402
from pdhms_restart.transfer_features import (  # noqa: E402
    FEATURE_DIMENSION, IMAGE_SIZE, FrozenResNet18, configure_determinism,
    normalized_imagenet_tensor,
)


KINDS = ("index", "noise_ar1", "noise_white")
#: Column 6 is the one `surface_segment_signal` averages and passes through untransformed, which is
#: why the null goes here: it then receives the same p05/p95 normalisation a real signal receives.
NULL_COLUMN = 6
NULL_SIGNAL = "pressure"
BATCH = 64


def record_key_of(cohort: Cohort, sample) -> str:
    return sample.path.relative_to(cohort.root).as_posix() + f"#t{sample.task_id}"


def lag1_autocorrelation(points: np.ndarray, signal: str) -> float:
    """The recording's own lag-1 autocorrelation, so a null can match its smoothness."""

    computed = surface_segment_signal(points, signal, DynamicRenderConfig())
    values = computed.transformed[computed.surface]
    if len(values) < 3:
        return 0.0
    first, second = values[:-1], values[1:]
    a = first - first.mean()
    b = second - second.mean()
    denominator = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    if denominator <= 0.0:
        return 0.0
    return float(np.clip(float((a * b).sum()) / denominator, -0.999, 0.999))


def null_points(points: np.ndarray, kind: str, record_key: str, signal: str) -> np.ndarray:
    """The same recording with its signal column replaced by a channel carrying no content."""

    out = points.astype(np.float64, copy=True)
    count = out.shape[0]
    if kind == "index":
        values = np.linspace(0.0, 1.0, count)
    else:
        seed = int.from_bytes(hashlib.sha256(record_key.encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        draws = rng.standard_normal(count)
        if kind == "noise_white":
            values = draws
        elif kind == "noise_ar1":
            rho = lag1_autocorrelation(points, signal)
            step = math.sqrt(max(1e-12, 1.0 - rho * rho))
            values = np.empty(count, dtype=np.float64)
            values[0] = draws[0]
            for index in range(1, count):
                values[index] = rho * values[index - 1] + step * draws[index]
        else:
            raise ValueError(kind)
    out[:, NULL_COLUMN] = values
    return out


def render(points: np.ndarray, record_key: str) -> np.ndarray:
    """The paper's own renderer: `identity` is documented to reproduce it exactly."""

    raster, _ = render_spatial_control_array(
        points,
        (NULL_SIGNAL,),
        DynamicRenderConfig(),
        control="identity",
        record_key=record_key,
        seed=0,
    )
    return raster


def verify_identity_path(cohort: Cohort, sample, signal: str, stored_row: np.ndarray) -> None:
    """Refuse to run unless the renderer used here reproduces the stored pipeline bit for bit."""

    raster, _ = render_spatial_control_array(
        cohort.load(sample),
        (signal,),
        DynamicRenderConfig(),
        control="identity",
        record_key=record_key_of(cohort, sample),
        seed=0,
    )
    if not np.array_equal(extract(raster).astype(np.float32), stored_row):
        raise ValueError(
            "The identity render does not reproduce the stored features; a null channel measured "
            "through this path would not be comparable with the authentic arm."
        )


def build(cohort: Cohort, model: FrozenResNet18, device: str) -> dict:
    metadata = load_metadata(cohort)
    samples = cohort.reader.index_samples(cohort.root, list(cohort.tasks))
    index = {(item.subject_id, int(item.task_id)): item for item in samples}
    ordered = [index[(row.subject_id, int(row.task_id))] for row in metadata.itertuples()]
    signal = next(
        name for encoding in cohort.encodings for name in ENCODING_SIGNALS[encoding]
    )
    verify_identity_path(
        cohort, ordered[0], signal, load_features(cohort, f"V0_{signal}_lpq_rgb")[0]
    )
    print(f"  identity render reproduces V0_{signal}_lpq_rgb exactly")

    diagnostics = {"signal": signal, "recordings": len(ordered)}
    for kind in KINDS:
        started = time.perf_counter()
        keys = [record_key_of(cohort, sample) for sample in ordered]

        def one(sample, key):
            points = null_points(cohort.load(sample), kind, key, signal)
            raster = render(points, key)
            return extract(raster), normalized_imagenet_tensor(
                preprocess(raster, output_size=IMAGE_SIZE)
            )

        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=N_JOBS, batch_size=2)(
                delayed(one)(sample, key) for sample, key in zip(ordered, keys, strict=True)
            )
        lpq = np.vstack([item[0] for item in results]).astype(np.float32)
        embedded = []
        for start in range(0, len(results), BATCH):
            batch = torch.stack([item[1] for item in results[start : start + BATCH]]).to(device)
            embedded.append(model(batch).cpu().numpy())
        resnet = np.concatenate(embedded).astype(np.float32)
        if resnet.shape != (len(ordered), FEATURE_DIMENSION):
            raise ValueError(f"Invalid null embedding {resnet.shape}.")
        np.savez_compressed(cohort.features_dir() / f"null_{kind}_lpq_rgb.npz", features=lpq)
        np.savez_compressed(cohort.features_dir() / f"null_{kind}_resnet18.npz", features=resnet)
        diagnostics[kind] = {
            "lpq_shape": list(lpq.shape),
            "resnet_shape": list(resnet.shape),
            "seconds": round(time.perf_counter() - started, 1),
        }
        print(f"  {kind}: LPQ {lpq.shape}, ResNet18 {resnet.shape}")
    return diagnostics


def arms_for() -> tuple[str, ...]:
    nulls = tuple(f"lpq_null_{kind}" for kind in KINDS)
    nulls += tuple(f"resnet18_null_{kind}" for kind in KINDS)
    return ("lpq_static", "lpq_selected", "resnet18_static", "resnet18_selected") + nulls


def main() -> None:
    configure_determinism()
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FrozenResNet18(backbone).to(device)
    for cohort in resolve_cohorts(sys.argv[1:] or ["zhu"]):
        print(f"\n=== {cohort.name}: Addendum E, null channels on {device}")
        diagnostics = build(cohort, model, device)
        save_json(diagnostics, cohort.out_dir("n1_null_channel") / "render.json")
        for splits in ("screening", "confirmation"):
            competitive_run(cohort, splits, f"n1_null_{splits}", arms_for())


if __name__ == "__main__":
    main()
