"""Reproduction of Casademunt (2023), using the thesis code (vibrantsalt/TFG @ c721578) unchanged.

Run from runs/casademunt (the thesis code expects PaHaW/ and generated/ in the working directory).
Deviations from the notebook, none affecting the method: crops are rendered in parallel worker
processes; crop images are cached in memory instead of re-read from disk every epoch; training runs
on the GPU; torch/random seeds are also set before model initialization so runs are repeatable.

Usage: c1_casademunt.py exact                      # the thesis split (seed 17, 62/13)
       c1_casademunt.py splits --n 10              # extra stratified 62/13 splits (seeds 1..n)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

WORKDIR = Path(__file__).resolve().parents[1] / "runs" / "casademunt"
os.chdir(WORKDIR)
sys.path.insert(0, str(WORKDIR))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from joblib import Parallel, delayed, parallel_config
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score

import nn as thesis_nn
import pahaw_loader

SIDE, JUMP, EPOCHS, SEED = 111, 1, 30, 17
DEVICE = torch.device("cuda")


def split(pd_status: dict, seed: int) -> tuple[list[int], list[int]]:
    """Notebook cell 11 (configuration 1)."""

    h_ids = [s for s in pd_status if pd_status[s][0] == 0]
    pd_ids = [s for s in pd_status if pd_status[s][0] == 1]
    random.Random(seed).shuffle(h_ids)
    random.Random(seed).shuffle(pd_ids)
    test = h_ids[:7] + pd_ids[:6]
    train = h_ids[7:] + pd_ids[6:]
    return sorted(train), sorted(test)


def render_all(task_number: int, subjects: list[int]) -> None:
    """Render every crop PNG in parallel (the thesis code skips existing files)."""

    def work(ids: list[int]) -> int:
        import os as _os, sys as _sys
        _os.chdir(WORKDIR)
        _sys.path.insert(0, str(WORKDIR))
        import matplotlib as _matplotlib
        _matplotlib.use("Agg")
        import pahaw_loader
        _, tasks = pahaw_loader.load()
        count = 0
        for subject_id in ids:
            for letters_set in tasks[subject_id][task_number].letters_sets_list:
                letters_set.generate_clippings(SIDE, JUMP)
                count += len(letters_set.clippings_list)
        return count

    chunks = [subjects[i::16] for i in range(16)]
    with parallel_config(backend="loky", inner_max_num_threads=1):
        counts = Parallel(n_jobs=16)(delayed(work)(chunk) for chunk in chunks if chunk)
    print(f"task {task_number}: {sum(counts)} crops rendered/verified", flush=True)


def cache_crops(tasks: dict, task_number: int, subject_ids: list[int], labels: dict) -> tuple[dict, dict]:
    """Returns name -> (clipping, label) and name -> float32 image in [0, 1] (ToTensor semantics)."""

    crops, images = {}, {}
    folder = Path("generated") / f"{task_number}_{SIDE}_{JUMP}"
    for subject_id in subject_ids:
        for letters_set in tasks[subject_id][task_number].letters_sets_list:
            letters_set.generate_clippings(SIDE, JUMP)
            for clipping in letters_set.clippings_list:
                crops[clipping.name] = (clipping, labels[subject_id][0])
    names = sorted(crops)
    with parallel_config(backend="threading"):
        arrays = Parallel(n_jobs=16)(delayed(lambda n: np.array(ImageOps.grayscale(Image.open(folder / n))))(n) for n in names)
    for name, array in zip(names, arrays, strict=True):
        images[name] = array
    return crops, images


def train_and_predict(tasks: dict, labels: dict, task_number: int, train_ids: list[int], test_ids: list[int], seed: int) -> dict:
    train_crops, train_images = cache_crops(tasks, task_number, train_ids, labels)
    test_crops, test_images = cache_crops(tasks, task_number, test_ids, labels)
    torch.manual_seed(47)
    model = thesis_nn.ConvolutionalNetwork(task_number, SIDE, JUMP, EPOCHS, train_ids).to(DEVICE)
    x_train = torch.from_numpy(np.stack([train_images[n] for n in sorted(train_crops)])).float().div(255).unsqueeze(1).to(DEVICE)
    y_train = torch.tensor([train_crops[n][1] for n in sorted(train_crops)], device=DEVICE)
    x_test = torch.from_numpy(np.stack([test_images[n] for n in sorted(test_crops)])).float().div(255).unsqueeze(1).to(DEVICE)
    # nn.train: torch.manual_seed(47), CrossEntropyLoss, Adam lr 1e-3, batch 10, shuffled, fixed epochs.
    torch.manual_seed(47)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(x_train), device=DEVICE)
        for start in range(0, len(order), 10):
            index = order[start:start + 10]
            loss = criterion(model(x_train[index]), y_train[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = torch.cat([model(x_test[i:i + 512]).argmax(1) for i in range(0, len(x_test), 512)]).cpu().numpy()
    for name, value in zip(sorted(test_crops), predictions, strict=True):
        test_crops[name][0].pd_predicted = int(value)
    random.seed(seed)
    rows = []
    for subject_id in test_ids:
        task = tasks[subject_id][task_number]
        task.predicted_h_length = task.predicted_pd_length = 0
        for letters_set in task.letters_sets_list:
            letters_set.predicted_strokes_list, letters_set.unpredicted_coordinates_list = [], []
            letters_set.predicted_h_length = letters_set.predicted_pd_length = 0
        task.generate_prediction_results()
        rows.append({"subject_id": subject_id, "task": task_number, "y_true": labels[subject_id][0], "y_pred": task.pd_predicted,
                     "pd_length": task.predicted_pd_length, "h_length": task.predicted_h_length})
    crop_accuracy = float(np.mean(predictions == np.array([test_crops[n][1] for n in sorted(test_crops)])))
    return {"rows": rows, "train_crops": len(train_crops), "test_crops": len(test_crops), "crop_accuracy": crop_accuracy}


def evaluate(split_seed: int, tasks_numbers=(2, 3, 4)) -> dict:
    labels, tasks = pahaw_loader.load()
    train_ids, test_ids = split(labels, split_seed)
    out = {"split_seed": split_seed, "test_ids": test_ids, "tasks": {}}
    for task_number in tasks_numbers:
        started = time.perf_counter()
        result = train_and_predict(tasks, labels, task_number, train_ids, test_ids, split_seed)
        truth = [r["y_true"] for r in result["rows"]]
        pred = [r["y_pred"] for r in result["rows"]]
        result.update(accuracy=100 * accuracy_score(truth, pred), f1_pd=100 * f1_score(truth, pred, pos_label=1, zero_division=0),
                      f1_macro=100 * f1_score(truth, pred, average="macro", zero_division=0), seconds=time.perf_counter() - started)
        out["tasks"][task_number] = result
        print(f"split {split_seed} task {task_number}: acc {result['accuracy']:.2f} F1(PD) {result['f1_pd']:.2f} "
              f"crop acc {100 * result['crop_accuracy']:.2f} ({result['train_crops']}/{result['test_crops']} crops, {result['seconds']:.0f}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["exact", "splits"])
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    labels, _ = pahaw_loader.load()
    subjects = sorted(labels)
    for task_number in (2, 3, 4):
        render_all(task_number, subjects)
    seeds = [SEED] if args.mode == "exact" else list(range(1, args.n + 1))
    Path("results").mkdir(exist_ok=True)
    for seed in seeds:
        target = Path("results") / f"split_{seed}.json"
        if target.exists():
            continue
        target.write_text(json.dumps(evaluate(seed), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
