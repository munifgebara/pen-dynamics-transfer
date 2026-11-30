"""Addendum L --- cross-corpus transfer inside the data format.

Addendum J answered the reviewer who says the descriptor is weak, and addendum K the one who says
nobody trained anything. What is left is the objection this paper's title invites: **the corpora
were never used together**. Every arm until now fits one cohort at a time, on 51 to 853
participants. This script pools them.

Exploratory, in the register addendum L declares: nothing found here is evidence for any claim in
the manuscript, and the partition guard of addendum K is reused unchanged, so no script of this
layer can open ``splits/confirmation.json``.

Three arms, run in this order because L3 may not be chosen from L2's numbers::

    .venv/Scripts/python scripts/l1_cross_corpus.py pretrain [target ...]
    .venv/Scripts/python scripts/l1_cross_corpus.py zeroshot [target ...]   # L1
    .venv/Scripts/python scripts/l1_cross_corpus.py finetune [target ...]   # L2
    .venv/Scripts/python scripts/l1_cross_corpus.py clean    [target ...]   # L3
    .venv/Scripts/python scripts/l1_cross_corpus.py night
    .venv/Scripts/python scripts/l1_cross_corpus.py report

**The leakage rule is the validity of the whole addendum**, so it is enforced and not described.
:func:`pool_for` namespaces every subject identifier by its cohort --- they collide across corpora,
and a silent collision is exactly how a participant would cross from pretraining into evaluation
--- and then asserts that the held-out cohort contributed no row at all. One checkpoint serves all
twenty-five outer folds of its target, which is sound because no participant and no fold of that
target was involved in making it.

L2 and L3 go through :func:`k1_finetune.run`, so "the K1 recipe" means that code and not a
reimplementation of it. Only the initialisation (L2) and the input planes (L3) differ.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BOOTSTRAP, COHORTS, RUNS, SELECTION_SEED, Cohort, load_json, resolve_cohorts, save_json,
)
import k1_finetune as k1  # noqa: E402
from stats import (  # noqa: E402
    bootstrap_ci, descriptive, majority_fusion, prepare, stratified_weights,
)

from pdhms_restart.lpq import preprocess  # noqa: E402
from pdhms_restart.transfer_features import IMAGE_SIZE, configure_determinism  # noqa: E402


#: Cohorts that carry an impairment endpoint, and so may be pretraining sources. Character
#: Trajectories (character identity) and SVC2004 (genuine versus forgery) are targets or nothing:
#: pooling either label into an impaired-versus-control target would be a label that means nothing.
#: Addendum L declares this exclusion and the reason it differs from what addendum K named.
SOURCES = ("pahaw", "parkinsonhw", "zhu", "drotar", "diagramo")

#: Smallest target first, so a night cut short leaves finished targets rather than one half-done.
TARGETS = ("zhu", "drotar", "parkinsonhw", "chartraj", "pahaw", "diagramo")

PRETRAIN_DIR = RUNS / "_pretrain"
MANIFEST = RUNS / "addendum_l_manifest.json"
STEP_ZERO = "l1_zeroshot"
STEP_FINETUNE = "l2_pretrained"
STEP_CLEAN = "l3_clean_stack"

#: Fixed here so it is in the manifest rather than in somebody's memory. The pretraining of a
#: target is one run, so the seed is one number per target, not per fold.
PRETRAIN_SEED = {name: SELECTION_SEED + 7000 + index for index, name in enumerate(TARGETS)}

_CACHE: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}


# --- the pool ----------------------------------------------------------------------------


def source_arrays(name: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Static planes, truth and a small frame for one source cohort, built once per process.

    ParkinsonHW arrives as its clean sub-cohort, because `k1_finetune.cohort_frame` is what every
    arm of this layer uses and that is what it returns.
    """

    if name not in _CACHE:
        cohort = COHORTS[name]
        metadata, _ = k1.cohort_frame(cohort)
        images = k1.planes(cohort, metadata, "k1_static")
        truth = (metadata.label.to_numpy() == cohort.positive_label).astype(np.int8)
        frame = pd.DataFrame(
            {
                "cohort": name,
                "subject": [f"{name}:{value}" for value in metadata.subject_id],
                "label": truth,
            }
        )
        _CACHE[name] = (images, truth, frame)
    return _CACHE[name]


def pool_for(target: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Every recording of every source cohort except the target, with namespaced subjects.

    The assertion is the leakage rule of addendum L. Subject identifiers collide across corpora
    ("01" exists in several), so the namespace is what makes the check meaningful, and the check is
    what makes the arm valid.
    """

    names = [name for name in SOURCES if name != target]
    images = np.concatenate([source_arrays(name)[0] for name in names])
    truth = np.concatenate([source_arrays(name)[1] for name in names])
    frame = pd.concat([source_arrays(name)[2] for name in names], ignore_index=True)
    assert (frame.cohort != target).all(), f"{target} leaked into its own pretraining pool"
    assert not frame.subject.str.startswith(f"{target}:").any(), "namespaced leak"
    assert len(frame) == len(images) == len(truth)
    return images, truth, frame


def held_in(frame: pd.DataFrame, seed: int) -> set[str]:
    """20 % of the pool's participants, stratified by cohort and label.

    Stratifying by cohort as well as label matters here and nowhere else in the project: a pool of
    five corpora of very different sizes would otherwise hold out a slice that is mostly DiaGraMo.
    """

    from sklearn.model_selection import StratifiedKFold

    subjects = (
        frame[["subject", "cohort", "label"]]
        .drop_duplicates("subject")
        .sort_values("subject")
        .reset_index(drop=True)
    )
    stratum = subjects.cohort.astype(str) + "|" + subjects.label.astype(str)
    splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
    _, held = next(iter(splitter.split(subjects.subject, stratum)))
    return set(subjects.iloc[held].subject.tolist())


# --- L1: pretraining, and the zero-shot number ---------------------------------------------


def pretrain(target: str, device: str) -> dict:
    """One checkpoint for one held-out target, on the pooled other impairment cohorts."""

    started = time.perf_counter()
    images, truth, frame = pool_for(target)
    seed = PRETRAIN_SEED[target]
    torch.manual_seed(seed)

    held = held_in(frame, seed)
    subject = frame.subject.to_numpy()
    fit_rows = np.flatnonzero(~np.isin(subject, list(held)))
    validation_rows = np.flatnonzero(np.isin(subject, list(held)))
    sources = sorted(frame.cohort.unique())
    print(
        f"\n=== pretrain for {target}: {len(frame)} recordings from {len(sources)} cohorts "
        f"({', '.join(sources)}), {len(fit_rows)} fit / {len(validation_rows)} held in",
        flush=True,
    )

    model = k1.network(3).to(device)
    positives = float(truth[fit_rows].sum())
    weight = torch.tensor(
        [(len(fit_rows) - positives) / max(positives, 1.0)], device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=k1.RECIPE["learning_rate"], weight_decay=k1.RECIPE["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=k1.RECIPE["epochs"])
    augment = v2.RandomAffine(
        degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=k1.background(3)
    )
    batch = k1.RECIPE["batch_size"]
    generator = torch.Generator().manual_seed(seed)

    best = (-1.0, 0, None)
    for epoch in range(k1.RECIPE["epochs"]):
        model.train()
        order = fit_rows[torch.randperm(len(fit_rows), generator=generator).numpy()]
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            if len(rows) < 2:
                continue
            values = augment(k1.to_float(torch.from_numpy(images[rows]).to(device)))
            targets = torch.from_numpy(truth[rows]).float().to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(k1.standardise(values, 3)).squeeze(1), targets)
            loss.backward()
            optimiser.step()
        schedule.step()
        scores = k1.predict(model, images, validation_rows, device, 3)
        score = k1.macro_f1(truth[validation_rows], (scores > 0).astype(int))
        print(f"  epoch {epoch + 1:2d}: held-in macro F1 {score:.4f}", flush=True)
        if score > best[0]:
            best = (score, epoch + 1, {k: v.detach().clone().cpu() for k, v in model.state_dict().items()})

    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best[2], PRETRAIN_DIR / f"{target}.pt")
    record = {
        "target": target,
        "sources": sources,
        "pool_recordings": int(len(frame)),
        "pool_participants": int(frame.subject.nunique()),
        "pool_positive_rate": round(float(truth.mean()), 4),
        "held_in_participants": int(len(held)),
        "seed": int(seed),
        "best_epoch": int(best[1]),
        "held_in_macro_f1": round(float(best[0]), 4),
        "recipe": k1.RECIPE,
        "device": device,
        "seconds": round(time.perf_counter() - started, 1),
    }
    save_json(record, PRETRAIN_DIR / f"{target}.json")
    print(
        f"  checkpoint for {target}: epoch {best[1]}, held-in macro F1 {best[0]:.4f}, "
        f"{record['seconds']} s",
        flush=True,
    )
    return record


def checkpoint(target: str) -> dict:
    path = PRETRAIN_DIR / f"{target}.pt"
    if not path.exists():
        raise SystemExit(f"no checkpoint for {target}: run `pretrain {target}` first")
    return torch.load(path, weights_only=True)


def participant_auc(predictions: pd.DataFrame) -> dict:
    """Mean ROC AUC over the five repeats, on the participant-level mean score.

    Declared in addendum L **before the run**, beside the primary macro F1 and for a stated reason:
    a zero-shot decision at logit > 0 is uncalibrated, so macro F1 can collapse from prior shift
    alone while the ordering still carries something. Reporting whichever of the two looked better
    afterwards is the move the protocol exists to prevent, so both are always printed.
    """

    from sklearn.metrics import roc_auc_score

    per_repeat = []
    for repeat, frame in predictions.groupby("repeat"):
        fused = frame.groupby("subject_id").agg(
            y_true=("y_true", "first"), score=("y_score", "mean")
        )
        if fused.y_true.nunique() < 2:
            continue
        per_repeat.append(float(roc_auc_score(fused.y_true, fused.score)))
    if not per_repeat:
        return {"participant_auc": float("nan"), "participant_auc_per_repeat": []}
    return {
        "participant_auc": round(float(np.mean(per_repeat)), 4),
        "participant_auc_per_repeat": [round(value, 4) for value in per_repeat],
    }


def zeroshot(target: str, device: str) -> dict:
    """L1: the checkpoint on the held-out cohort, no fine-tuning and no calibration.

    The outer splits are reused for the **evaluation geometry only** --- each participant is scored
    once per repeat, exactly as in every other arm, so the bootstrap and the fusion are the ones
    the rest of the study uses. The model is fixed, so every fold shares it and the forward pass
    runs once over the cohort.
    """

    started = time.perf_counter()
    cohort = COHORTS[target]
    metadata, splits = k1.cohort_frame(cohort)
    truth = (metadata.label.to_numpy() == cohort.positive_label).astype(np.int8)
    images = k1.planes(cohort, metadata, "k1_static")

    model = k1.network(3)
    model.load_state_dict(checkpoint(target))
    model = model.to(device)
    scores = k1.predict(model, images, np.arange(len(metadata)), device, 3)
    print(
        f"\n=== {target} l1_zeroshot: {len(metadata)} recordings scored by the pooled checkpoint",
        flush=True,
    )

    records = []
    for outer in splits["outer_splits"]:
        test_ids = [str(value) for value in outer["test_subject_ids"]]
        for row in np.flatnonzero(np.isin(metadata.subject_id.to_numpy(), test_ids)):
            records.append(
                {
                    "repeat": int(outer["repeat"]),
                    "outer_fold": int(outer["outer_fold"]),
                    "task_id": int(metadata.task_id.iloc[row]),
                    "subject_id": metadata.subject_id.iloc[row],
                    "y_true": int(truth[row]),
                    "y_pred": int(scores[row] > 0),
                    "y_score": float(scores[row]),
                    "arm": "l1_zeroshot",
                    "selected_representation": "l1_zeroshot",
                }
            )
    return _write(cohort, STEP_ZERO, "l1_zeroshot", records, started, device, extra={
        "pretrain": load_json(PRETRAIN_DIR / f"{target}.json"),
        "calibration": "none; decision at logit > 0, as declared",
    })


# --- L3: the clean signal plane ------------------------------------------------------------


def clean_planes(cohort: Cohort, metadata: pd.DataFrame, arm: str) -> np.ndarray:
    """L3 (K-note 2's K2b): ink density on plane 0, the signal itself on the others.

    K2's plane *i* is ``ink * signal_i``, which hands the network the same number for a faint
    pixel at high signal and a dense pixel at low signal. Here plane *i* is the signal alone,
    **masked to the ink support**: the renderer leaves blank paper at red 255, and an unmasked
    plane would therefore read as maximum signal everywhere there is no ink, which is a worse
    defect than the conflation it is meant to remove. Off the support the plane is zero, and
    density is carried by plane 0 alone, which is what K-note 2 declared.
    """

    static_paths = [RUNS / value for value in metadata["image_V0_static"]]
    names = k1.signal_encodings(cohort)
    signal_paths = {
        name: [RUNS / value for value in metadata[f"image_V0_{name}"]] for name in names
    }
    stacks = []
    for index, static_path in enumerate(static_paths):
        static = preprocess(k1.read_rgb(static_path), IMAGE_SIZE)
        ink = 255 - static[:, :, 0]
        support = ink > 0
        layers = [ink]
        for name in names:
            red = preprocess(k1.read_rgb(signal_paths[name][index]), IMAGE_SIZE)[:, :, 0]
            layers.append(np.where(support, red, 0).astype(np.uint8))
        stacks.append(np.stack(layers))
    return np.stack(stacks)


# --- shared writing ------------------------------------------------------------------------


def _write(
    cohort: Cohort,
    step: str,
    arm: str,
    records: list[dict],
    started: float,
    device: str,
    extra: dict | None = None,
) -> dict:
    """The summary every arm of this project writes, so L1 is read by the same tools."""

    out = cohort.out_dir(step)
    predictions = pd.DataFrame(records)
    predictions.to_csv(out / "task_predictions.csv.gz", index=False)
    fused = majority_fusion(predictions, ["arm"])
    fused.to_csv(out / "participant_predictions.csv", index=False)

    participants, labels, cells = prepare(predictions)
    _, _, fused_cells = prepare(fused)
    weights = stratified_weights(labels, BOOTSTRAP["resamples"], BOOTSTRAP["seed"])
    t_mean, t_low, t_high = bootstrap_ci(predictions, weights, participants, cells)
    p_mean, p_low, p_high = bootstrap_ci(fused, weights, participants, fused_cells)
    auc = participant_auc(predictions)
    summary = {
        "arm": arm,
        "recording_macro_f1": t_mean,
        "recording_ci_low": t_low,
        "recording_ci_high": t_high,
        "participant_macro_f1": p_mean,
        "participant_ci_low": p_low,
        "participant_ci_high": p_high,
        "participant_auc": auc["participant_auc"],
        **{f"participant_{k}": v for k, v in descriptive(fused, "score").items()},
    }
    pd.DataFrame([summary]).to_csv(out / "summary.csv", index=False)
    record = {
        "cohort": cohort.name,
        "arm": arm,
        "step": step,
        "splits": "screening",
        "participant_macro_f1": round(p_mean, 4),
        "recording_macro_f1": round(t_mean, 4),
        **auc,
        "device": device,
        "seconds": round(time.perf_counter() - started, 1),
        **(extra or {}),
    }
    save_json(record, out / "manifest.json")
    print(
        f"  {cohort.name} {arm}: participant macro F1 {p_mean:.4f} [{p_low:.4f}, {p_high:.4f}], "
        f"AUC {auc['participant_auc']}, {record['seconds']} s",
        flush=True,
    )
    return record


# --- the report ----------------------------------------------------------------------------


def floors() -> dict[str, float]:
    """The acquisition floor each cohort's row of `m1_across_cohorts.ROWS` names.

    Taken from there rather than from `d1_capture_floor` directly, so the number is the one the
    paper prints --- which for ParkinsonHW is the clean sub-cohort's own confirmation run.
    """

    from m1_across_cohorts import ROWS

    out = {}
    for row in ROWS:
        scores = dict(
            pd.read_csv(row.floor / "summary.csv")[["arm", "participant_macro_f1"]].itertuples(
                index=False, name=None
            )
        )
        out[row.key] = round(float(scores["capture_artifact"]), 4)
    return out


def report() -> None:
    floor = floors()
    rows = []
    for name in TARGETS:
        cohort = COHORTS[name]
        key = "parkinsonhw_clean" if name == "parkinsonhw" else name
        entry: dict = {"cohort": key, "floor": floor.get(key)}
        for column, step in (
            ("k1_static", "k1_static"),
            ("k2_stack", "k2_stack"),
            ("l1_zeroshot", STEP_ZERO),
            ("l2_pretrained", STEP_FINETUNE),
            ("l3_clean", STEP_CLEAN),
        ):
            path = cohort.step_dir(step) / "summary.csv"
            if path.exists():
                frame = pd.read_csv(path)
                entry[column] = round(float(frame.participant_macro_f1.iloc[0]), 4)
                if column == "l1_zeroshot" and "participant_auc" in frame:
                    entry["l1_auc"] = round(float(frame.participant_auc.iloc[0]), 4)
        rows.append(entry)
    table = pd.DataFrame(rows)
    if "l2_pretrained" in table and "k1_static" in table:
        table["l2_minus_k1"] = (table.l2_pretrained - table.k1_static).round(4)
    if "l3_clean" in table and "k2_stack" in table:
        table["l3_minus_k2"] = (table.l3_clean - table.k2_stack).round(4)
    print(table.to_string(index=False))

    print(
        "\nL1 is descriptive: no bar, filed as measured and not tested. Its macro F1 is an "
        "uncalibrated zero-shot decision at logit > 0 and its AUC is the threshold-free companion, "
        "both declared in addendum L before the run."
    )
    if "l2_minus_k1" in table:
        cleared = table.dropna(subset=["l2_minus_k1"]).query("l2_minus_k1 >= 0.05")
        missing = int(table.l2_minus_k1.isna().sum())
        verdict = (
            f"incomplete, {missing} target(s) still to run"
            if missing
            else ("take to a fresh exploratory seed" if len(cleared) >= 2 else "not met")
        )
        print(f"\nL2 bar, +0.05 over K1 in at least two cohorts: cleared in {len(cleared)} "
              f"-> {verdict}")

    crossings = []
    for row in table.itertuples():
        if row.floor is None or pd.isna(row.floor):
            continue
        before = max(
            (value for value in (getattr(row, "k1_static", np.nan),
                                 getattr(row, "k2_stack", np.nan)) if not pd.isna(value)),
            default=np.nan,
        )
        after = [getattr(row, name, np.nan) for name in ("l1_zeroshot", "l2_pretrained", "l3_clean")]
        after = [value for value in after if not pd.isna(value)]
        if not after or pd.isna(before):
            continue
        if before <= row.floor < max(after):
            crossings.append(row.cohort)
    print(
        "\nSecond trigger, a cohort crossing its acquisition floor where it did not before: "
        + (", ".join(crossings) if crossings else "none")
    )
    if crossings:
        print(
            "  Addendum L, in the wording of H20: a crossing is reported as a failure of the "
            "floor guard and as this project's most interesting result, not as a win for the "
            "method. It needs a confirmation run under a further addendum before it is a claim."
        )
    save_json({"per_cohort": rows, "floor_crossings": crossings}, RUNS / "addendum_l_report.json")


# --- drivers -------------------------------------------------------------------------------


def night(targets: tuple[str, ...] = TARGETS) -> None:
    """Every stage in the declared order, skipping what is already written. Safe to run again.

    The order is the addendum's: L1 before L2, and L3 only after both, so that L3 cannot be
    chosen from L2's numbers. A failure in one target must not take the night down.
    """

    configure_determinism()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_json(MANIFEST) if MANIFEST.exists() else {}

    def attempt(label: str, call) -> None:
        try:
            state.setdefault("runs", []).append(call())
        except Exception as failure:
            print(f"{label}: FAILED, {type(failure).__name__}: {failure}", flush=True)
            state.setdefault("failures", []).append(
                {"stage": label, "error": f"{type(failure).__name__}: {failure}"}
            )
        save_json(state, MANIFEST)

    for target in targets:
        if (PRETRAIN_DIR / f"{target}.pt").exists():
            print(f"pretrain {target}: already written, skipping", flush=True)
        else:
            attempt(f"pretrain {target}", lambda t=target: pretrain(t, device))
        if (COHORTS[target].step_dir(STEP_ZERO) / "summary.csv").exists():
            print(f"{target} l1_zeroshot: already written, skipping", flush=True)
        elif (PRETRAIN_DIR / f"{target}.pt").exists():
            attempt(f"zeroshot {target}", lambda t=target: zeroshot(t, device))

    # The pooled source arrays are about 700 MB and nothing after this point reads them, while
    # DiaGraMo's five-plane stack for L3 is nearly a gigabyte of its own.
    _CACHE.clear()

    for target in targets:
        if (COHORTS[target].step_dir(STEP_FINETUNE) / "summary.csv").exists():
            print(f"{target} l2_pretrained: already written, skipping", flush=True)
            continue
        if not (PRETRAIN_DIR / f"{target}.pt").exists():
            print(f"{target} l2_pretrained: no checkpoint, skipping", flush=True)
            continue
        attempt(
            f"finetune {target}",
            lambda t=target: k1.run(
                COHORTS[t],
                "l2_pretrained",
                device,
                step=STEP_FINETUNE,
                initial_state=checkpoint(t),
                build=lambda cohort, metadata, arm: k1.planes(cohort, metadata, "k1_static"),
            ),
        )
    report()

    for target in targets:
        if (COHORTS[target].step_dir(STEP_CLEAN) / "summary.csv").exists():
            print(f"{target} l3_clean_stack: already written, skipping", flush=True)
            continue
        attempt(
            f"clean {target}",
            lambda t=target: k1.run(
                COHORTS[t], "l3_clean_stack", device, step=STEP_CLEAN, build=clean_planes
            ),
        )
    report()


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "report":
        report()
        return
    names = [cohort.name for cohort in resolve_cohorts(sys.argv[2:]) if cohort.clinical]
    targets = tuple(name for name in TARGETS if name in names) or TARGETS
    if stage == "night":
        night(targets)
        return
    if stage not in ("pretrain", "zeroshot", "finetune", "clean"):
        raise SystemExit(__doc__)
    configure_determinism()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = load_json(MANIFEST) if MANIFEST.exists() else {}
    for target in targets:
        if stage == "pretrain":
            record = pretrain(target, device)
        elif stage == "zeroshot":
            record = zeroshot(target, device)
        elif stage == "finetune":
            record = k1.run(
                COHORTS[target], "l2_pretrained", device, step=STEP_FINETUNE,
                initial_state=checkpoint(target),
                build=lambda cohort, metadata, arm: k1.planes(cohort, metadata, "k1_static"),
            )
        else:
            record = k1.run(
                COHORTS[target], "l3_clean_stack", device, step=STEP_CLEAN, build=clean_planes
            )
        state.setdefault("runs", []).append(record)
        save_json(state, MANIFEST)


if __name__ == "__main__":
    main()
