"""E4: per-task CNNs on minimaps — small CNN from scratch and fine-tuned ResNet18 (GPU).

For every outer split and task: choose the number of epochs on the first inner fold of that
task, retrain from a fresh initialization on all outer-training participants, predict the
outer-test participants. Images are cached on the GPU; the affine augmentation of cnn-v1
(rotation ±3°, translation ±3 %, scale 0.95–1.05, white fill) is applied per image on the GPU.

Usage: s7_cnn.py <small|resnet18> <static|speed_altitude_azimuth>
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from common import RUNS, load_json, load_metadata, save_json
from pdhms_restart.cnn_model import SmallHandwritingCNN
from pdhms_restart.data import POSITIVE_LABEL
from pdhms_restart.lpq import load_rgb, preprocess

DEVICE = torch.device("cuda")
SETTINGS = {
    "small": {"image_size": 128, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 16,
              "max_epochs": 60, "min_epochs": 12, "patience": 10, "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5),
              "master_seed": 202609071},
    "resnet18": {"image_size": 224, "lr": 1e-4, "weight_decay": 1e-4, "batch_size": 16,
                 "max_epochs": 30, "min_epochs": 6, "patience": 6, "mean": (0.485, 0.456, 0.406),
                 "std": (0.229, 0.224, 0.225), "master_seed": 202609072},
}
AUGMENT = {"degrees": 3.0, "translate": 0.03, "scale": (0.95, 1.05)}


def seed_value(master: int, repeat: int, fold: int, task: int, phase: int) -> int:
    return int(np.random.SeedSequence([master, repeat, fold, task, phase]).generate_state(1, dtype=np.uint32)[0])


def build_model(kind: str) -> nn.Module:
    if kind == "small":
        return SmallHandwritingCNN(dropout=0.30)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Per-image random affine on [0, 1] images with white padding."""

    n = batch.shape[0]
    rand = torch.rand((n, 4), generator=generator, device=batch.device)
    angle = (rand[:, 0] * 2 - 1) * math.radians(AUGMENT["degrees"])
    scale = AUGMENT["scale"][0] + rand[:, 1] * (AUGMENT["scale"][1] - AUGMENT["scale"][0])
    tx = (rand[:, 2] * 2 - 1) * AUGMENT["translate"] * 2
    ty = (rand[:, 3] * 2 - 1) * AUGMENT["translate"] * 2
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, -tx], 1), torch.stack([sin, cos, -ty], 1)], 1)
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return 1.0 - F.grid_sample(1.0 - batch, grid, align_corners=False, padding_mode="zeros")


def run_epoch(model, images, labels, order, optimizer, criterion, normalize, generator, scaler, batch_size):
    model.train()
    losses = []
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        batch = augment(images[index].float() / 255.0, generator)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(normalize(batch)).view(-1)
            loss = criterion(logits.float(), labels[index])
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


@torch.no_grad()
def predict(model, images, index, normalize, batch_size=64):
    model.eval()
    outputs = []
    for start in range(0, len(index), batch_size):
        batch = images[index[start:start + batch_size]].float() / 255.0
        with torch.autocast("cuda", dtype=torch.float16):
            outputs.append(torch.sigmoid(model(normalize(batch)).view(-1).float()))
    return torch.cat(outputs).cpu().numpy()


def train(kind, settings, images, labels, train_index, epochs, seed, normalize, validation=None):
    torch.manual_seed(seed)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    model = build_model(kind).to(DEVICE).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    y_train = labels[train_index]
    positives = float(y_train.sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y_train) - positives) / positives], device=DEVICE))
    scaler = torch.amp.GradScaler("cuda")
    best = (-1.0, float("inf"), 1)
    stale, history = 0, []
    for epoch in range(1, epochs + 1):
        order = torch.as_tensor(order_rng.permutation(train_index), device=DEVICE)
        loss = run_epoch(model, images, labels, order, optimizer, criterion, normalize, generator, scaler,
                         settings["batch_size"])
        if validation is None:
            continue
        probability = predict(model, images, validation, normalize)
        truth = labels[validation].cpu().numpy()
        score = f1_score(truth, (probability >= 0.5).astype(int), average="macro", labels=[0, 1], zero_division=0)
        eps = 1e-7
        val_loss = float(-np.mean(truth * np.log(probability + eps) + (1 - truth) * np.log(1 - probability + eps)))
        history.append({"epoch": epoch, "train_loss": loss, "validation_macro_f1": score, "validation_loss": val_loss})
        if score > best[0] + 1e-12 or (abs(score - best[0]) <= 1e-12 and val_loss < best[1] - 1e-6):
            best, stale = (score, val_loss, epoch), 0
        else:
            stale += 1
        if epoch >= settings["min_epochs"] and stale >= settings["patience"]:
            break
    return model, best[2], history


def main() -> None:
    kind, encoding = sys.argv[1], sys.argv[2]
    settings = SETTINGS[kind]
    out = RUNS / "e4_cnn" / f"{kind}__{encoding}"
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    metadata = load_metadata()
    splits = load_json(RUNS / "cv_splits.json")
    started = time.perf_counter()
    cache = out.parent / f"cache_{encoding}_{settings['image_size']}.npy"
    if cache.exists():
        array = np.load(cache)
    else:
        array = np.stack([preprocess(load_rgb(RUNS / p), output_size=settings["image_size"])
                          for p in metadata[f"image_{encoding}"]]).transpose(0, 3, 1, 2)
        np.save(cache, array)
    images = torch.from_numpy(np.ascontiguousarray(array)).to(DEVICE)
    labels = torch.as_tensor((metadata.label == POSITIVE_LABEL).to_numpy(np.float32), device=DEVICE)
    mean = torch.tensor(settings["mean"], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor(settings["std"], device=DEVICE).view(1, 3, 1, 1)
    normalize = lambda batch: ((batch - mean) / std).contiguous(memory_format=torch.channels_last)
    print(f"{kind} {encoding}: images {tuple(images.shape)} ready in {time.perf_counter() - started:.0f}s", flush=True)
    subjects = metadata.subject_id.to_numpy()
    tasks = metadata.task_id.to_numpy()
    for outer in splits["outer_splits"]:
        repeat, fold = int(outer["repeat"]), int(outer["outer_fold"])
        unit_path = out / f"r{repeat:02}_f{fold:02}.json"
        if unit_path.exists():
            continue
        rows, histories = [], []
        for task in range(1, 15):
            inner = outer["tasks"][str(task)]["splits"][0]
            in_task = tasks == task
            outer_train = np.flatnonzero(in_task & np.isin(subjects, outer["train_subject_ids"]))
            outer_test = np.flatnonzero(in_task & np.isin(subjects, outer["test_subject_ids"]))
            inner_train = np.flatnonzero(in_task & np.isin(subjects, inner["train_subject_ids"]))
            validation = np.flatnonzero(in_task & np.isin(subjects, inner["validation_subject_ids"]))
            _, epochs, history = train(kind, settings, images, labels, inner_train, settings["max_epochs"],
                                       seed_value(settings["master_seed"], repeat, fold, task, 1), normalize, validation)
            model, _, _ = train(kind, settings, images, labels, outer_train, epochs,
                                seed_value(settings["master_seed"], repeat, fold, task, 2), normalize)
            probability = predict(model, images, outer_test, normalize)
            for index, value in zip(outer_test, probability, strict=True):
                rows.append({"repeat": repeat, "outer_fold": fold, "task_id": task, "subject_id": subjects[index],
                             "y_true": int(labels[index].item()), "y_pred": int(value >= 0.5), "y_score": float(value),
                             "selected_epoch": epochs})
            histories.extend({"task_id": task, **row} for row in history)
            del model
        save_json({"predictions": rows, "history": histories}, unit_path)
        print(f"{kind} {encoding} r{repeat} f{fold} done {time.perf_counter() - started:.0f}s", flush=True)
    units = [load_json(path) for path in sorted(out.glob("r*_f*.json"))]
    pd.DataFrame([row for unit in units for row in unit["predictions"]]).to_csv(out / "task_predictions.csv", index=False)
    pd.DataFrame([row for unit in units for row in unit["history"]]).to_csv(out / "epoch_history.csv.gz", index=False)
    save_json({"settings": settings, "augmentation": AUGMENT, "units": len(units),
               "seconds_this_session": time.perf_counter() - started}, out / "manifest.json")


if __name__ == "__main__":
    main()
