"""Addendum C1/C2: the 258-child cohort of arXiv 2607.09826 and its 74 kinematic features per task.

Features follow the paper's eleven categories and counts; the paper gives no formulas, so each
definition below is ours. Input is the dataset's `clean_data` merged JSON, as in the paper.
"""

from __future__ import annotations

import json
import re
import time

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from scipy import stats

from common import DATASET_ROOT, N_JOBS, RUNS, save_json

CLEAN = DATASET_ROOT / "data" / "clean_data"
OUT = RUNS / "paper"
SLOT = {1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9, 11: 10, 12: 11, 13: 12, 14: 13, 15: 14, 16: 14}
NAMES = (
    [f"velocity_{n}" for n in ("mean", "std", "median", "max", "p95", "abs_vx_mean", "abs_vy_mean", "cv")]
    + [f"acceleration_{n}" for n in ("abs_mean", "std", "abs_max", "abs_median", "abs_ax_mean", "abs_ay_mean")]
    + [f"jerk_{n}" for n in ("abs_mean", "std", "abs_max")]
    + ["velocity_peaks_per_s", "velocity_peak_height_mean", "velocity_sign_changes_per_s"]
    + ["pen_lifts_count", "pen_lifts_per_s", "air_interval_mean_s"]
    + [f"pressure_{n}" for n in ("mean", "std", "median", "max", "min", "p95", "abs_rate_mean", "rate_std")]
    + ["tilt_mean", "tilt_std", "azimuth_mean", "azimuth_std"]
    + ["duration_s", "surface_time_s", "air_time_s", "air_time_ratio", "surface_path", "air_path", "bbox_width", "bbox_height"]
    + ["curvature_median", "curvature_iqr"]
    + [f"{s}_{m}" for s in ("velocity", "acceleration", "pressure") for m in ("entropy", "skewness", "kurtosis")] + ["tilt_entropy"]
    + [f"rms_{s}" for s in ("x", "y", "pressure", "tilt", "azimuth", "velocity", "acceleration")]
    + [f"dominant_freq_{s}" for s in ("x", "y", "pressure", "tilt", "azimuth", "velocity", "acceleration")]
    + [f"velocity_energy_{b}" for b in ("0_2hz", "2_4hz", "4_8hz", "8_12hz", "12_50hz")]
)
assert len(NAMES) == 74


def entropy(values: np.ndarray) -> float:
    if values.size < 2 or np.ptp(values) == 0:
        return 0.0
    counts, _ = np.histogram(values, bins=32)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def safe(function, values, default=0.0):
    return float(function(values)) if values.size else default


def spectrum(t: np.ndarray, signal: np.ndarray, rate: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    if t.size < 8 or t[-1] - t[0] <= 0:
        return np.zeros(1), np.zeros(1)
    grid = np.arange(t[0], t[-1], 1.0 / rate)
    resampled = np.interp(grid, t, signal)
    resampled = resampled - resampled.mean()
    power = np.abs(np.fft.rfft(resampled)) ** 2
    return np.fft.rfftfreq(grid.size, 1.0 / rate), power


def features(record: dict) -> np.ndarray:
    data = record["data"]
    columns = [np.asarray(data[k], dtype=float) for k in ("x", "y", "time", "pen_status", "azimuth", "tilt", "pressure")]
    points = np.column_stack(columns)
    keep = np.r_[np.diff(points[:, 2]) != 0, True]
    x, y, t, status, azimuth, tilt, pressure = points[keep].T
    on = status > 0
    dt = np.diff(t)
    seg = on[:-1] & on[1:] & (dt > 0)
    vx = np.where(seg, np.diff(x) / np.where(dt > 0, dt, 1), 0.0)
    vy = np.where(seg, np.diff(y) / np.where(dt > 0, dt, 1), 0.0)
    v_all = np.hypot(vx, vy)
    v = v_all[seg]
    mid_dt = dt[1:]
    seg2 = seg[:-1] & seg[1:]
    ax = np.diff(vx)[seg2] / mid_dt[seg2]
    ay = np.diff(vy)[seg2] / mid_dt[seg2]
    a_signed = np.diff(v_all)[seg2] / mid_dt[seg2]
    a_mag = np.hypot(ax, ay)
    seg3 = seg2[:-1] & seg2[1:]
    j = (np.diff(np.diff(v_all) / np.where(mid_dt > 0, mid_dt, 1)))[seg3] / dt[2:][seg3] if seg3.any() else np.zeros(0)
    duration = float(t[-1] - t[0]) if t.size > 1 else 0.0
    surface_time = float(dt[seg].sum())
    transitions = np.diff(np.r_[0, on.astype(int), 0])
    starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    strokes = len(starts)
    air_intervals = t[starts[1:]] - t[stops[:-1] - 1] if strokes > 1 else np.zeros(0)
    peaks = int(np.count_nonzero((v_all[1:-1] > v_all[:-2]) & (v_all[1:-1] > v_all[2:]) & seg[1:-1])) if v_all.size > 2 else 0
    peak_heights = v_all[1:-1][(v_all[1:-1] > v_all[:-2]) & (v_all[1:-1] > v_all[2:]) & seg[1:-1]] if v_all.size > 2 else np.zeros(0)
    sign_changes = int(np.count_nonzero(np.diff(np.sign(vx[seg])) != 0) + np.count_nonzero(np.diff(np.sign(vy[seg])) != 0))
    p_on = pressure[on]
    p_rate = (np.diff(pressure)[seg] / dt[seg])
    step = np.hypot(np.diff(x), np.diff(y))
    air_seg = (~on[:-1]) & (~on[1:])
    curvature = np.zeros(0)
    if seg2.any():
        speed = v_all[:-1][seg2]
        cross = np.abs(vx[:-1][seg2] * ay - vy[:-1][seg2] * ax)
        valid = speed > 1e-6
        curvature = cross[valid] / speed[valid] ** 3
    rate_s = lambda n: n / duration if duration > 0 else 0.0
    values = [
        safe(np.mean, v), safe(np.std, v), safe(np.median, v), safe(np.max, v), safe(lambda s: np.percentile(s, 95), v),
        safe(np.mean, np.abs(vx[seg])), safe(np.mean, np.abs(vy[seg])), safe(np.std, v) / safe(np.mean, v) if safe(np.mean, v) > 0 else 0.0,
        safe(np.mean, np.abs(a_signed)), safe(np.std, a_signed), safe(np.max, np.abs(a_signed)), safe(np.median, np.abs(a_signed)),
        safe(np.mean, np.abs(ax)), safe(np.mean, np.abs(ay)),
        safe(np.mean, np.abs(j)), safe(np.std, j), safe(np.max, np.abs(j)),
        rate_s(peaks), safe(np.mean, peak_heights), rate_s(sign_changes),
        float(max(strokes - 1, 0)), rate_s(max(strokes - 1, 0)), safe(np.mean, air_intervals),
        safe(np.mean, p_on), safe(np.std, p_on), safe(np.median, p_on), safe(np.max, p_on), safe(np.min, p_on),
        safe(lambda s: np.percentile(s, 95), p_on), safe(np.mean, np.abs(p_rate)), safe(np.std, p_rate),
        safe(np.mean, tilt[on]), safe(np.std, tilt[on]), safe(np.mean, azimuth[on]), safe(np.std, azimuth[on]),
        duration, surface_time, max(duration - surface_time, 0.0), max(duration - surface_time, 0.0) / duration if duration > 0 else 0.0,
        float(step[seg].sum()), float(step[air_seg].sum()),
        float(np.ptp(x[on])) if on.any() else 0.0, float(np.ptp(y[on])) if on.any() else 0.0,
        safe(np.median, curvature), safe(lambda s: np.subtract(*np.percentile(s, [75, 25])), curvature),
    ]
    for signal in (v, a_signed, p_on):
        values += [entropy(signal), float(stats.skew(signal)) if signal.size > 2 and np.ptp(signal) > 0 else 0.0,
                   float(stats.kurtosis(signal)) if signal.size > 3 and np.ptp(signal) > 0 else 0.0]
    values.append(entropy(tilt[on]))
    t_mid = t[:-1][seg]
    t_mid2 = t[1:-1][seg2]
    series = [(t, x), (t, y), (t[on], p_on), (t[on], tilt[on]), (t[on], azimuth[on]), (t_mid, v), (t_mid2, a_signed)]
    values += [float(np.sqrt(np.mean((s - s.mean()) ** 2))) if s.size else 0.0 for _, s in series]
    for ts, s in series:
        freqs, power = spectrum(ts, s)
        values.append(float(freqs[1:][np.argmax(power[1:])]) if power.size > 1 else 0.0)
    freqs, power = spectrum(t_mid, v)
    total = power[1:].sum()
    for low, high in ((0, 2), (2, 4), (4, 8), (8, 12), (12, 50)):
        band = power[(freqs > low) & (freqs <= high)].sum()
        values.append(float(band / total) if total > 0 else 0.0)
    array = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(array), array, 0.0)


def participant(path: str) -> tuple[dict, np.ndarray | None]:
    content = json.loads(open(path, encoding="utf-8").read())
    pid = path.split("\\")[-1].split("/")[-1].replace("_merged.json", "")
    cognitive = next((v for k, v in content.items() if k.endswith("cognitive_test_data")), [])
    info = cognitive[0] if cognitive else {}
    tasks = {}
    for key, record in content.items():
        match = re.search(r"_TSK(\d+)\(TA\)", key)
        if match:
            tasks[SLOT[int(match.group(1))]] = record
    row = {"subject_id": pid, "group": info.get("group"), "site_type_ppp": info.get("site_type_ppp"),
           "class": info.get("class"), "flag_to_omit_total": info.get("flag_to_omit_total"), "n_tasks": len(tasks)}
    if len(tasks) != 14 or info.get("group") is None:
        return row, None
    return row, np.stack([features(tasks[slot]) for slot in range(1, 15)])


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(str(p) for p in CLEAN.glob("*_merged.json"))
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=N_JOBS, verbose=2)(delayed(participant)(p) for p in paths)
    rows = [row for row, matrix in results if matrix is not None]
    cohort = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    matrices = {row["subject_id"]: matrix for row, matrix in results if matrix is not None}
    tensor = np.stack([matrices[s] for s in cohort.subject_id])
    cohort.to_csv(OUT / "cohort.csv", index=False)
    np.savez_compressed(OUT / "kinematic74.npz", features=tensor, names=np.asarray(NAMES))
    save_json({"participants": len(cohort), "by_group": cohort.group.value_counts().to_dict(),
               "shape": list(tensor.shape), "seconds": time.perf_counter() - started}, OUT / "r1_manifest.json")
    print(len(cohort), cohort.group.value_counts().to_dict(), tensor.shape, f"{time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
