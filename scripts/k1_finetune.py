"""Addendum K, arms K1 and K2 --- a 2026 training recipe on the images already on disk.

Everything else in this project describes an image with a frozen descriptor and fits a small
classifier on top. This script trains the network itself. It is **exploratory**: addendum K says in
its first line that nothing found here is evidence for any claim in the manuscript, and the only
route from here into the paper is one confirmation run under an arm named in a later addendum.

**The partition guard is the point of this file.** Addendum K forbids any script of the layer from
opening ``splits/confirmation.json``. :func:`screening_splits` is the only way this module obtains a
partition, it loads the screening file by name and it refuses to continue unless the master seed is
the screening one. There is no flag that changes it.

Two arms, both with the recipe fixed in K-note 1 and no search::

    .venv/Scripts/python scripts/k1_finetune.py k1_static [cohort ...]
    .venv/Scripts/python scripts/k1_finetune.py k2_stack  [cohort ...]
    .venv/Scripts/python scripts/k1_finetune.py report

``k1_static`` fine-tunes ImageNet ResNet18 on the bare trace: the baseline without which K2 cannot
be told apart from "any training at all beats a frozen descriptor".

``k2_stack`` is the one new idea of the addendum. The nine encodings of this study exist because LPQ
wants three channels and ImageNet wants three channels; a convolutional network does not. K2 feeds
**one ink plane plus one plane per available signal** --- two planes for Zhu, five for PaHaW. No
re-rendering is needed to build them: :func:`render_dynamic_array` paints an isolated signal into
the **red channel alone**, with the other two held constant, so the red channel of an existing
single-signal PNG *is* the normalised signal along the trace. The stack is assembled from the
images on disk, cropped by the static plane's own bounding box so every plane is in register.

Planes, fixed here: plane 0 is ink density, ``1 - gray(static)/255``; plane *i* is
``ink * red_i/255`` for the *i*-th single-signal encoding in the cohort's declaration order. The
affine scale of a plane does not matter, because K2 re-initialises the first convolution.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BOOTSTRAP, CONFIRMATION, ENCODING_SIGNALS, RANDOMIZATION_SEED, RUNS, SELECTION_SEED,
    VALIDATION, Cohort, load_json, load_metadata, resolve_cohorts, save_json,
)
from a1_parkinsonhw_source import SOURCE_POSITIVE, annotated_metadata  # noqa: E402
from stats import (  # noqa: E402
    bootstrap_ci, descriptive, majority_fusion, prepare, stratified_weights,
)

from pdhms_restart.evaluation import build_splits  # noqa: E402
from pdhms_restart.lpq import preprocess  # noqa: E402
from pdhms_restart.transfer_features import (  # noqa: E402
    IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE, configure_determinism,
)


ARMS = ("k1_static", "k2_stack")
STEP = {"k1_static": "k1_static", "k2_stack": "k2_stack"}
MANIFEST = RUNS / "addendum_k_manifest.json"

#: K-note 1, in full. Nothing here is searched, and nothing here is read from a metric.
RECIPE = {
    "initialisation": "torchvision ResNet18 IMAGENET1K_V1",
    "optimiser": "AdamW",
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "epochs": 20,
    "schedule": "cosine to zero, no warm restart",
    "batch_size": 32,
    "loss": "BCEWithLogits, positive class weighted by the training class ratio",
    "augmentation": "affine +-7 deg, translate 5 %, scale 0.95-1.05; no horizontal flip",
    "early_stop": "best recording macro F1 on an inner validation split of 20 % of training participants",
    "image_size": IMAGE_SIZE,
}


def guard(splits: dict) -> dict:
    """Refuse any partition that is not the screening one.

    Addendum K: the confirmation splits of master seed 20261219 are not read by any script of this
    layer. The check is here rather than in a comment because a comment cannot fail.
    """

    seed = int(splits["master_seed"])
    if seed == int(CONFIRMATION["master_seed"]):
        raise SystemExit(
            "refusing to run: this partition carries the CONFIRMATION master seed. Addendum K "
            "runs on the screening splits only."
        )
    if seed != int(VALIDATION["master_seed"]):
        raise SystemExit(f"refusing to run: unexpected master seed {seed}.")
    return splits


def cohort_frame(cohort: Cohort) -> tuple[pd.DataFrame, dict]:
    """The recordings this addendum evaluates, and their screening partition.

    ParkinsonHW is its clean sub-cohort everywhere in this study --- `new_dataset` PD plus the
    controls, as addendum C2 declared --- so here too. That sub-cohort has no stored split file,
    so its partition is built by the same constructor the other layers use, with the screening
    master seed rather than the confirmation one.
    """

    if cohort.name == "parkinsonhw":
        metadata = annotated_metadata()
        keep = (metadata.source_dir.to_numpy() == SOURCE_POSITIVE) | (
            metadata.label.to_numpy() == cohort.negative_label
        )
        frame = metadata[keep].reset_index(drop=True)
        splits = build_splits(
            frame,
            repeats=VALIDATION["repeats"],
            outer_folds=VALIDATION["outer_folds"],
            inner_folds=VALIDATION["inner_folds"],
            master_seed=VALIDATION["master_seed"],
        )
        return frame, guard(splits)
    return load_metadata(cohort), guard(load_json(cohort.out_dir("splits") / "screening.json"))


def signal_encodings(cohort: Cohort) -> list[str]:
    """The cohort's single-signal encodings, in declaration order."""

    return [name for name in cohort.encodings if len(ENCODING_SIGNALS[name]) == 1]


def planes(cohort: Cohort, metadata: pd.DataFrame, arm: str) -> np.ndarray:
    """Every recording as a uint8 stack, in metadata order.

    K1 gets the static RGB image the frozen arms get. K2 gets ink plus one plane per signal, all
    cropped by the static plane's bounding box so the planes are in register.
    """

    static_paths = [RUNS / value for value in metadata["image_V0_static"]]
    if arm == "k1_static":
        return np.stack([preprocess(read_rgb(path), IMAGE_SIZE) for path in static_paths]).transpose(
            0, 3, 1, 2
        )

    names = signal_encodings(cohort)
    signal_paths = {
        name: [RUNS / value for value in metadata[f"image_V0_{name}"]] for name in names
    }
    stacks = []
    for index, static_path in enumerate(static_paths):
        static = preprocess(read_rgb(static_path), IMAGE_SIZE)
        ink = 255 - static[:, :, 0]
        layers = [ink]
        for name in names:
            red = preprocess(read_rgb(signal_paths[name][index]), IMAGE_SIZE)[:, :, 0]
            layers.append(((ink.astype(np.uint16) * red) // 255).astype(np.uint8))
        stacks.append(np.stack(layers))
    return np.stack(stacks)


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def to_float(batch: torch.Tensor) -> torch.Tensor:
    """uint8 planes to [0, 1], the scale augmentation is applied on."""

    return batch.float() / 255.0


def standardise(values: torch.Tensor, channels: int) -> torch.Tensor:
    """Three channels get the ImageNet statistics, as the frozen arm does; a stack gets [-1, 1]."""

    if channels == 3:
        mean = values.new_tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1)
        std = values.new_tensor(IMAGENET_STD).reshape(1, 3, 1, 1)
        return (values - mean) / std
    return (values - 0.5) / 0.5


def background(channels: int) -> float:
    """What a rotation uncovers: white paper for an RGB render, no ink for a stack.

    Filling with anything else would put a grey frame in the training images and nowhere else.
    """

    return 1.0 if channels == 3 else 0.0


def network(channels: int) -> nn.Module:
    """ImageNet ResNet18 with a logistic head, and a first convolution for `channels` planes.

    For a stack the pretrained 7x7 kernel is averaged over its three input channels and replicated,
    scaled by 3/channels so the pre-activation magnitude is unchanged. Declared in K-note 1 as the
    only place the pretrained weights are adapted.
    """

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if channels != 3:
        pretrained = model.conv1.weight.data
        kernel = pretrained.mean(dim=1, keepdim=True).repeat(1, channels, 1, 1) * (3.0 / channels)
        model.conv1 = nn.Conv2d(channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.conv1.weight.data.copy_(kernel)
    model.fc = nn.Linear(512, 1)
    return model


def macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(truth, predicted, average="macro", zero_division=0))


def inner_validation(metadata: pd.DataFrame, train_ids: list[str], seed: int) -> set[str]:
    """20 % of the training participants, stratified, drawn with the fold's own seed."""

    from sklearn.model_selection import StratifiedKFold

    subjects = (
        metadata[metadata.subject_id.isin(train_ids)][["subject_id", "label"]]
        .drop_duplicates()
        .sort_values("subject_id")
        .reset_index(drop=True)
    )
    splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
    _, held = next(iter(splitter.split(subjects.subject_id, subjects.label)))
    return set(subjects.iloc[held].subject_id.tolist())


def fit_fold(
    images: np.ndarray,
    truth: np.ndarray,
    metadata: pd.DataFrame,
    outer: dict,
    device: str,
    augment: v2.Transform,
    initial_state: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """One outer fold: train, early-stop on an inner split, predict the test participants.

    ``initial_state`` replaces the ImageNet initialisation with a checkpoint, which is what
    addendum L's L2 needs; ``None`` is the K arms and leaves this function exactly as it ran.
    """

    channels = images.shape[1]
    seed = SELECTION_SEED + 1000 * int(outer["repeat"]) + int(outer["outer_fold"])
    torch.manual_seed(seed)

    train_ids = [str(value) for value in outer["train_subject_ids"]]
    held = inner_validation(metadata, train_ids, seed)
    subject = metadata.subject_id.to_numpy()
    fit_rows = np.flatnonzero(np.isin(subject, train_ids) & ~np.isin(subject, list(held)))
    validation_rows = np.flatnonzero(np.isin(subject, list(held)))
    test_rows = np.flatnonzero(np.isin(subject, [str(v) for v in outer["test_subject_ids"]]))

    model = network(channels)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model = model.to(device)
    positives = float(truth[fit_rows].sum())
    negatives = float(len(fit_rows) - positives)
    weight = torch.tensor([negatives / max(positives, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=RECIPE["learning_rate"], weight_decay=RECIPE["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=RECIPE["epochs"])
    batch = min(RECIPE["batch_size"], len(fit_rows))
    generator = torch.Generator().manual_seed(seed)

    best = (-1.0, 0, None)
    for epoch in range(RECIPE["epochs"]):
        model.train()
        order = fit_rows[torch.randperm(len(fit_rows), generator=generator).numpy()]
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            if len(rows) < 2:
                continue
            values = augment(to_float(torch.from_numpy(images[rows]).to(device)))
            inputs = standardise(values, channels)
            targets = torch.from_numpy(truth[rows]).float().to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(inputs).squeeze(1), targets)
            loss.backward()
            optimiser.step()
        schedule.step()
        predicted = predict(model, images, validation_rows, device, channels)
        score = macro_f1(truth[validation_rows], (predicted > 0).astype(int))
        if score > best[0]:
            best = (score, epoch + 1, {k: v.detach().clone() for k, v in model.state_dict().items()})

    model.load_state_dict(best[2])
    scores = predict(model, images, test_rows, device, channels)
    return test_rows, scores, {"best_epoch": best[1], "inner_macro_f1": round(best[0], 4)}


@torch.inference_mode()
def predict(
    model: nn.Module, images: np.ndarray, rows: np.ndarray, device: str, channels: int
) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, len(rows), 64):
        chunk = rows[start : start + 64]
        inputs = standardise(to_float(torch.from_numpy(images[chunk]).to(device)), channels)
        output.append(model(inputs).squeeze(1).float().cpu().numpy())
    return np.concatenate(output) if output else np.zeros(0)


def run(
    cohort: Cohort,
    arm: str,
    device: str,
    *,
    step: str | None = None,
    initial_state: dict | None = None,
    build=None,
) -> dict:
    """One arm on one cohort: the recipe of K-note 1, verbatim, over the screening folds.

    The three keyword arguments exist for addendum L and default to the K behaviour: ``step`` is
    where the arm writes, ``initial_state`` replaces the ImageNet initialisation, and ``build``
    replaces :func:`planes`. L's arms go through this function rather than a copy of it, so
    "the K1 recipe" in addendum L means this code and not a reimplementation of it.
    """

    started = time.perf_counter()
    step = step or STEP[arm]
    metadata, splits = cohort_frame(cohort)
    truth = (metadata.label.to_numpy() == cohort.positive_label).astype(np.int8)
    images = (build or planes)(cohort, metadata, arm)
    channels = images.shape[1]
    print(
        f"\n=== {cohort.name} {arm}: {len(metadata)} recordings, {channels} planes, "
        f"{len(splits['outer_splits'])} outer folds",
        flush=True,
    )
    augment = v2.RandomAffine(
        degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=background(channels)
    )

    records, diagnostics = [], []
    for outer in splits["outer_splits"]:
        rows, scores, note = fit_fold(
            images, truth, metadata, outer, device, augment, initial_state
        )
        for row, score in zip(rows, scores, strict=True):
            records.append(
                {
                    "repeat": int(outer["repeat"]),
                    "outer_fold": int(outer["outer_fold"]),
                    "task_id": int(metadata.task_id.iloc[row]),
                    "subject_id": metadata.subject_id.iloc[row],
                    "y_true": int(truth[row]),
                    "y_pred": int(score > 0),
                    "y_score": float(score),
                    "arm": arm,
                    "selected_representation": arm,
                }
            )
        diagnostics.append({"repeat": int(outer["repeat"]), "outer_fold": int(outer["outer_fold"]),
                            **note})
        print(f"  fold {outer['repeat']}.{outer['outer_fold']}: {note}", flush=True)

    out = cohort.out_dir(step)
    predictions = pd.DataFrame(records)
    predictions.to_csv(out / "task_predictions.csv.gz", index=False)
    fused = majority_fusion(predictions, ["arm"])
    fused.to_csv(out / "participant_predictions.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "folds.csv", index=False)

    participants, labels, cells = prepare(predictions)
    _, _, fused_cells = prepare(fused)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])
    t_mean, t_low, t_high = bootstrap_ci(predictions, weights, participants, cells)
    p_mean, p_low, p_high = bootstrap_ci(fused, weights, participants, fused_cells)
    summary = {
        "arm": arm,
        "recording_macro_f1": t_mean,
        "recording_ci_low": t_low,
        "recording_ci_high": t_high,
        "participant_macro_f1": p_mean,
        "participant_ci_low": p_low,
        "participant_ci_high": p_high,
        **{f"participant_{k}": v for k, v in descriptive(fused, "score").items()},
    }
    pd.DataFrame([summary]).to_csv(out / "summary.csv", index=False)
    record = {
        "cohort": cohort.name, "arm": arm, "step": step, "planes": int(channels),
        "splits": "screening",
        "master_seed": int(splits["master_seed"]), "recipe": RECIPE, "device": device,
        "participant_macro_f1": round(p_mean, 4), "recording_macro_f1": round(t_mean, 4),
        "seconds": round(time.perf_counter() - started, 1),
    }
    save_json(record, out / "manifest.json")
    print(f"  {cohort.name} {arm}: participant macro F1 {p_mean:.4f} "
          f"[{p_low:.4f}, {p_high:.4f}], {record['seconds']} s", flush=True)
    return record


def report() -> None:
    """K2 against K1 on the bare trace, which is the comparison addendum K declared."""

    from common import COHORTS

    rows = []
    for name in ("parkinsonhw", "zhu", "diagramo", "drotar", "pahaw", "chartraj"):
        cohort = COHORTS[name]
        entry = {"cohort": "parkinsonhw_clean" if name == "parkinsonhw" else name}
        for arm in ARMS:
            path = cohort.step_dir(STEP[arm]) / "summary.csv"
            if path.exists():
                entry[arm] = round(float(pd.read_csv(path).participant_macro_f1.iloc[0]), 4)
        # The screening-split frozen run on the same recordings: for ParkinsonHW that is the
        # clean sub-cohort of addendum B1, not the full cohort of e3_competitive.
        frozen = cohort.step_dir(
            "b1_new_plus_controls" if name == "parkinsonhw" else "e3_competitive"
        ) / "summary.csv"
        if frozen.exists():
            scores = dict(
                pd.read_csv(frozen)[["arm", "participant_macro_f1"]].itertuples(
                    index=False, name=None
                )
            )
            entry["lpq_static_frozen"] = round(scores.get("lpq_static", float("nan")), 4)
        if len(entry) > 1:
            rows.append(entry)
    table = pd.DataFrame(rows)
    if table.empty:
        print("nothing to report yet")
        return
    if {"k1_static", "k2_stack"} <= set(table.columns):
        table["k2_minus_k1"] = (table.k2_stack - table.k1_static).round(4)
    print(table.to_string(index=False))
    print(
        "\nThe frozen column is the per-task LPQ arm on the same screening splits. K-note 1: the "
        "K arms pool tasks, so that column is context, not a paired comparison."
    )
    if "k2_minus_k1" in table:
        cleared = table[table.k2_minus_k1 >= 0.05]
        print(f"\nAddendum K bar is +0.05 in at least two cohorts: cleared in "
              f"{len(cleared)} -> {'take to a fresh exploratory seed' if len(cleared) >= 2 else 'not met'}")
    save_json({"per_cohort": rows}, RUNS / "addendum_k_report.json")


#: Smallest first, so a night that is cut short still leaves finished cohorts rather than one
#: half-done. DiaGraMo is last because it is as large as the other five together.
ORDER = ("zhu", "drotar", "parkinsonhw", "chartraj", "pahaw", "diagramo")


def night() -> None:
    """Every cohort, both arms, skipping what is already written. Safe to run again."""

    from common import COHORTS

    configure_determinism()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    previous = load_json(MANIFEST) if MANIFEST.exists() else {}
    for arm in ARMS:
        for name in ORDER:
            cohort = COHORTS[name]
            if (cohort.step_dir(STEP[arm]) / "summary.csv").exists():
                print(f"{name} {arm}: already written, skipping", flush=True)
                continue
            try:
                previous.setdefault("runs", []).append(run(cohort, arm, device))
            except Exception as failure:  # one cohort must not take the night down
                print(f"{name} {arm}: FAILED, {type(failure).__name__}: {failure}", flush=True)
                previous.setdefault("failures", []).append(
                    {"cohort": name, "arm": arm, "error": f"{type(failure).__name__}: {failure}"}
                )
            save_json(previous, MANIFEST)
    report()


def main() -> None:
    arm = sys.argv[1] if len(sys.argv) > 1 else ""
    if arm == "report":
        report()
        return
    if arm == "night":
        night()
        return
    if arm not in ARMS:
        raise SystemExit(__doc__)
    configure_determinism()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cohorts = [cohort for cohort in resolve_cohorts(sys.argv[2:]) if cohort.clinical]
    previous = load_json(MANIFEST) if MANIFEST.exists() else {}
    for cohort in cohorts:
        previous.setdefault("runs", []).append(run(cohort, arm, device))
        save_json(previous, MANIFEST)


if __name__ == "__main__":
    main()
