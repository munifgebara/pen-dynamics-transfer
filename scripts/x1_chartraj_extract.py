"""Materialise UCI Character Trajectories as one recording file per sample.

The archive ships a single MATLAB cell array, not per-recording files, so nothing in this
project's reader contract can address a sample. This step writes one plain-text recording per
sample, in the same shape every other cohort is read from: a declared point count on the first
line, then one row per sample point.

What the released data actually is, and what has to be undone here:

* Rows are **pen-tip velocity**, not position: the authors numerically differentiated and
  Gaussian-smoothed (sigma 2) the captured trajectory before release, and divided by
  ``consts.datanorm``. Position is recovered by undoing the normalisation and integrating, which
  makes this the one cohort of the study whose trace is a reconstruction and whose speed channel
  is the quantity actually stored. ``PROTOCOL-chartraj.md`` records the consequence.
* The third row is the derivative of pen-tip force. It is integrated the same way and shifted so
  its minimum is zero, which puts it on the same footing as any other pressure channel: a
  non-negative per-sample signal with no physical unit attached.
* Capture was at 200 Hz, so timestamps are reconstructed as exact 5 ms steps. There is no clock
  origin and no sampling-rate variation anywhere in this cohort, which is why its capture floor
  is chance by construction rather than by luck.
* The authors kept only characters with a single pen-down segment, but the released samples
  carry a lead-out in which the integrated force sits at its minimum: the pen has left the
  surface. Contact is therefore declared as **positive derived force**, which is the same
  criterion the authors state they used to segment the characters, and which removes a trailing
  stroke that is visible in a plot of the raw reconstruction.

    .venv/Scripts/python scripts/x1_chartraj_extract.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATA, save_json  # noqa: E402


ROOT = DATA / "chartraj"
ARCHIVE = ROOT / "mixoutALL_shifted.mat"
SAMPLES = ROOT / "samples"
SAMPLE_PERIOD_MS = 5.0  # 200 Hz, stated by the dataset documentation


def main() -> None:
    archive = sio.loadmat(ARCHIVE, squeeze_me=True, struct_as_record=False)
    consts, mixout = archive["consts"], archive["mixout"]
    key = [str(value) for value in np.atleast_1d(consts.key)]
    labels = np.atleast_1d(consts.charlabels).astype(int)
    datanorm = np.asarray(consts.datanorm, dtype=np.float64)

    SAMPLES.mkdir(parents=True, exist_ok=True)
    for existing in SAMPLES.glob("*.txt"):
        existing.unlink()

    counts: dict[str, int] = {}
    for index, (series, label) in enumerate(zip(mixout, labels, strict=True)):
        character = key[label - 1]
        values = np.asarray(series, dtype=np.float64) * datanorm[:, None]
        position = np.cumsum(values[:2], axis=1)
        force = np.cumsum(values[2])
        force = force - force.min()
        time_ms = np.arange(position.shape[1], dtype=np.float64) * SAMPLE_PERIOD_MS
        state = (force > 0.0).astype(np.float64)
        points = np.column_stack((position[0], position[1], time_ms, state, force))

        counts[character] = counts.get(character, 0) + 1
        path = SAMPLES / f"{character}_{counts[character]:04d}.txt"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(f"{points.shape[0]}\n")
            np.savetxt(stream, points, fmt="%.6f")

    save_json(
        {
            "samples": int(len(mixout)),
            "characters": key,
            "per_character": dict(sorted(counts.items())),
            "datanorm": datanorm.tolist(),
            "sample_period_ms": SAMPLE_PERIOD_MS,
            "source_columns": ["x", "y", "time_ms", "state", "pressure"],
            "note": "velocity integrated to position; force derivative integrated and shifted",
        },
        ROOT / "extraction.json",
    )
    print(f"wrote {len(mixout)} recordings to {SAMPLES}")
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
