"""Frozen DINOv2 ViT-B/14 embeddings --- the descriptor of addendum J.

The same discipline as :mod:`transfer_features`, for the same reason: this module turns an image
on disk into a vector and must be incapable of anything else. The backbone cannot train, cannot
adapt a running statistic, cannot see a label and cannot be handed a tensor of the wrong shape or
dtype without raising. Two poolings come out of one forward pass --- the final-layer CLS token,
which addendum J fixes as the primary representation, and the mean over the patch tokens, which it
declares as its one permitted sensitivity --- so that the sensitivity cannot be obtained from a
second, differently configured pass.

Preprocessing is deliberately *not* defined here. It is
:func:`pdhms_restart.transfer_features.prepared_image`, the one the ResNet18 arm uses, because the
comparison addendum J makes is between descriptors and is only clean if both receive the identical
image. See correction J-1 in ``protocols/PROTOCOL-common.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import hashlib
import os

import numpy as np
import torch
from torch import nn

from .transfer_features import IMAGE_SIZE, model_state_sha256, prepared_image

#: Fixed in addendum J before anything ran. Not a variable.
MODEL_ID = "facebook/dinov2-base"
FEATURE_DIMENSION = 768
PATCH_SIZE = 14


class FrozenDinoV2(nn.Module):
    """DINOv2 ViT-B/14 as a pure function from a batch of images to two poolings."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        hidden = int(getattr(backbone.config, "hidden_size", -1))
        patch = int(getattr(backbone.config, "patch_size", -1))
        if hidden != FEATURE_DIMENSION or patch != PATCH_SIZE:
            raise ValueError(
                f"Expected DINOv2 ViT-B/14 (hidden {FEATURE_DIMENSION}, patch {PATCH_SIZE}), "
                f"got hidden {hidden}, patch {patch}."
            )
        self.backbone = backbone
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "FrozenDinoV2":
        """A surrounding pipeline cannot put this extractor into training mode."""

        super().train(False)
        return self

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if any(module.training for module in self.modules()):
            raise RuntimeError("Every backbone module must remain in eval mode.")
        if any(parameter.requires_grad for parameter in self.parameters()):
            raise RuntimeError("Every backbone parameter must remain frozen.")
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Expected a batch of 3 by 224 by 224 images.")
        if images.dtype != torch.float32:
            raise ValueError("Frozen feature extraction requires float32 input.")
        tokens = self.backbone(pixel_values=images).last_hidden_state
        if tokens.ndim != 3 or tokens.shape[2] != FEATURE_DIMENSION or tokens.shape[1] < 2:
            raise RuntimeError(f"Unexpected token tensor {tuple(tokens.shape)}.")
        cls = tokens[:, 0]
        patch_mean = tokens[:, 1:].mean(dim=1)
        for name, value in (("CLS", cls), ("patch mean", patch_mean)):
            if value.shape != (len(images), FEATURE_DIMENSION) or not torch.isfinite(value).all():
                raise RuntimeError(f"Invalid DINOv2 {name} features.")
        return cls, patch_mean


def load_frozen_dinov2() -> tuple[FrozenDinoV2, dict]:
    """Load the published weights and return the model beside what identifies them.

    The digest is of the weight file as it sits in the cache, so a run can be told apart from a
    run against different bytes under the same name.
    """

    from transformers import AutoModel  # imported here: the package must import without it

    backbone = AutoModel.from_pretrained(MODEL_ID)
    model = FrozenDinoV2(backbone)
    weights = sorted(
        Path(os.path.expanduser("~/.cache/huggingface/hub")).glob(
            "models--facebook--dinov2-base/**/*.safetensors"
        )
    )
    digests = [
        {"file": path.name, "bytes": path.stat().st_size,
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in weights
    ]
    return model, {
        "model_id": MODEL_ID,
        "hidden_size": FEATURE_DIMENSION,
        "patch_size": PATCH_SIZE,
        "weight_files": digests,
        "state_sha256": model_state_sha256(model),
    }


@dataclass(frozen=True)
class Embedding:
    """Both poolings for a list of images, in the order the images were given."""

    cls: np.ndarray
    patch_mean: np.ndarray
    first_batch_bitwise_repeatable: bool


def embed(
    model: FrozenDinoV2,
    paths: Sequence[Path],
    *,
    device: str = "cpu",
    batch_size: int = 64,
    prepare_batch=None,
) -> Embedding:
    """Embed in input order. Labels never enter this function.

    ``prepare_batch`` maps a list of paths to a list of prepared tensors. The default decodes
    sequentially; a caller with cores to spare passes a parallel one. Either way the preparation
    is :func:`transfer_features.prepared_image`, the ResNet18 arm's own.
    """

    if batch_size < 1 or not paths:
        raise ValueError("Provide a positive batch size and at least one image.")
    if prepare_batch is None:
        prepare_batch = lambda chunk: [prepared_image(path)[0] for path in chunk]
    model.to(device)
    before = model_state_sha256(model)
    cls_chunks, patch_chunks = [], []
    repeatable = False
    for start in range(0, len(paths), batch_size):
        tensors = prepare_batch(paths[start : start + batch_size])
        batch = torch.stack(tensors).to(device)
        cls, patch_mean = model(batch)
        if start == 0:
            again = model(batch)
            repeatable = bool(torch.equal(cls, again[0]) and torch.equal(patch_mean, again[1]))
        cls_chunks.append(cls.float().cpu().numpy())
        patch_chunks.append(patch_mean.float().cpu().numpy())
    if model_state_sha256(model) != before:
        raise RuntimeError("The backbone state changed during extraction.")
    return Embedding(
        cls=np.concatenate(cls_chunks).astype(np.float32),
        patch_mean=np.concatenate(patch_chunks).astype(np.float32),
        first_batch_bitwise_repeatable=repeatable,
    )
