"""Participant-level endpoints, stratified bootstrap and paired randomization.

Predictions are reduced to confusion-count indicators per participant and evaluation cell
(repeat × task). Resampling participants then only needs matrix products, so all repeats and
tasks of a participant always move together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def indicator_tensor(predictions: pd.DataFrame, participants: list[str], cells: list[tuple]) -> np.ndarray:
    """Array (participants, cells, 4) with tp, fp, fn, tn indicators; missing cells are zero."""

    tensor = np.zeros((len(participants), len(cells), 4), dtype=np.float64)
    p_index = {value: i for i, value in enumerate(participants)}
    c_index = {value: i for i, value in enumerate(cells)}
    frame = predictions
    rows = frame.subject_id.map(p_index).to_numpy()
    cols = [c_index[(int(r), int(t))] for r, t in zip(frame.repeat, frame.task_id, strict=True)]
    truth, pred = frame.y_true.to_numpy(), frame.y_pred.to_numpy()
    kind = np.select([(truth == 1) & (pred == 1), (truth == 0) & (pred == 1), (truth == 1) & (pred == 0)], [0, 1, 2], 3)
    np.add.at(tensor, (rows, np.asarray(cols), kind), 1.0)
    return tensor


def macro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """counts[..., 4] -> macro F1 per cell (NaN-free)."""

    tp, fp, fn, tn = (counts[..., i] for i in range(4))
    pos_den, neg_den = 2 * tp + fp + fn, 2 * tn + fp + fn
    f_pos = np.divide(2 * tp, pos_den, out=np.zeros_like(tp), where=pos_den > 0)
    f_neg = np.divide(2 * tn, neg_den, out=np.zeros_like(tn), where=neg_den > 0)
    return (f_pos + f_neg) / 2


def endpoint(tensor: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Mean macro F1 over cells; weights (B, participants) give bootstrap replicates."""

    if weights is None:
        return macro_f1_from_counts(tensor.sum(axis=0)).mean()
    counts = np.einsum("bp,pck->bck", weights, tensor)
    return macro_f1_from_counts(counts).mean(axis=1)


def stratified_weights(labels: np.ndarray, resamples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.zeros((resamples, len(labels)))
    for value in np.unique(labels):
        members = np.flatnonzero(labels == value)
        draws = rng.integers(0, len(members), size=(resamples, len(members)))
        for b in range(resamples):
            np.add.at(weights[b], members[draws[b]], 1.0)
    return weights


def prepare(predictions: pd.DataFrame) -> tuple[list[str], np.ndarray, list[tuple]]:
    participants = sorted(predictions.subject_id.unique())
    labels = predictions.drop_duplicates("subject_id").set_index("subject_id").loc[participants, "y_true"].to_numpy()
    cells = sorted({(int(r), int(t)) for r, t in zip(predictions.repeat, predictions.task_id, strict=True)})
    return participants, labels, cells


def bootstrap_ci(predictions: pd.DataFrame, weights: np.ndarray, participants: list[str], cells: list[tuple]) -> tuple[float, float, float]:
    tensor = indicator_tensor(predictions, participants, cells)
    values = endpoint(tensor, weights)
    return float(endpoint(tensor)), float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def paired_test(a: pd.DataFrame, b: pd.DataFrame, participants: list[str], cells: list[tuple],
                resamples: int, seed: int, weights: np.ndarray) -> dict:
    """Two-sided participant-wise swap randomization and bootstrap CI of the difference."""

    ta, tb = indicator_tensor(a, participants, cells), indicator_tensor(b, participants, cells)
    observed = float(endpoint(ta) - endpoint(tb))
    rng = np.random.default_rng(seed)
    swap = rng.integers(0, 2, size=(resamples, len(participants))).astype(np.float64)
    count_a = np.einsum("bp,pck->bck", 1 - swap, ta) + np.einsum("bp,pck->bck", swap, tb)
    count_b = np.einsum("bp,pck->bck", swap, ta) + np.einsum("bp,pck->bck", 1 - swap, tb)
    null = macro_f1_from_counts(count_a).mean(axis=1) - macro_f1_from_counts(count_b).mean(axis=1)
    p_value = float((np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12) + 1) / (resamples + 1))
    boot = endpoint(ta, weights) - endpoint(tb, weights)
    return {"delta": observed, "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
            "p_value": p_value}


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted.tolist()


def majority_fusion(task_predictions: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    """Majority of available task labels per participant; ties go to the positive class."""

    keys = [*group, "repeat", "outer_fold", "subject_id"]
    fused = (task_predictions.groupby(keys, sort=True)
             .agg(y_true=("y_true", "first"), score=("y_pred", "mean"), tasks=("task_id", "nunique"))
             .reset_index())
    fused["y_pred"] = (fused.score >= 0.5).astype(int)
    fused["task_id"] = 0
    return fused


def descriptive(predictions: pd.DataFrame, score: str) -> dict:
    """Mean over repeats of pooled-fold metrics."""

    rows = []
    for _, frame in predictions.groupby("repeat"):
        truth, pred = frame.y_true.to_numpy(), frame.y_pred.to_numpy()
        rows.append({"macro_f1": f1_score(truth, pred, average="macro", labels=[0, 1], zero_division=0),
                     "balanced_accuracy": balanced_accuracy_score(truth, pred),
                     "accuracy": accuracy_score(truth, pred),
                     "sensitivity_hd": float(np.mean(pred[truth == 1] == 1)),
                     "specificity_td": float(np.mean(pred[truth == 0] == 0)),
                     "roc_auc": roc_auc_score(truth, frame[score]) if frame[score].nunique() > 1 else np.nan})
    return pd.DataFrame(rows).mean().to_dict()
