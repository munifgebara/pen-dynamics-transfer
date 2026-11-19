"""Render a contact sheet per cohort so axis order, units and the contact rule can be seen.

Nothing here feeds a model. Its only job is the step the project's checklist puts before any
metric: look at the images. For Drotar-Dobes it also renders the transposed reading of the
first two columns, because a wrong axis assignment is invisible in any number but obvious in
a picture of handwriting.

    .venv/Scripts/python scripts/h0_visual_check.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import COHORTS, RUNS  # noqa: E402

from pdhms_restart.dynamic_image import DynamicRenderConfig, render_dynamic_array
from pdhms_restart.static_image import StaticRenderConfig, render_static_array


THUMBNAIL = 256
OUTPUT = RUNS / "visual_check"


def panel(points: np.ndarray, encodings: tuple[str, ...]) -> list[np.ndarray]:
    """One static raster followed by one raster per requested signal."""

    rasters = [render_static_array(points, StaticRenderConfig())]
    for signal in encodings:
        rasters.append(render_dynamic_array(points, signal, DynamicRenderConfig())[0])
    return rasters


def contact_sheet(rows: list[tuple[str, list[np.ndarray]]], path: Path) -> None:
    """Write a labelled grid of thumbnails."""

    width = max(len(images) for _, images in rows)
    sheet = Image.new("RGB", (width * THUMBNAIL, len(rows) * (THUMBNAIL + 16)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for row, (caption, images) in enumerate(rows):
        top = row * (THUMBNAIL + 16)
        draw.text((4, top + 2), caption, fill=(0, 0, 0))
        for column, raster in enumerate(images):
            thumbnail = Image.fromarray(raster, mode="RGB").resize(
                (THUMBNAIL, THUMBNAIL), Image.Resampling.LANCZOS
            )
            sheet.paste(thumbnail, (column * THUMBNAIL, top + 16))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, format="PNG", optimize=True)
    print(f"wrote {path}")


def main() -> None:
    for name, cohort in COHORTS.items():
        reader = cohort.reader
        samples = reader.index_samples(cohort.root)
        signals = tuple(signal for signal in cohort.signals)
        print(f"{name}: {len(samples)} recordings, signals {('static',) + signals}")
        rows: list[tuple[str, list[np.ndarray]]] = []
        for sample in cohort.visual_examples(samples):
            points = cohort.load(sample)
            caption = f"{sample.subject_id} t{sample.task_id} {sample.label}"
            rows.append((caption, panel(points, signals)))
        contact_sheet(rows, OUTPUT / f"{name}.png")

    # Axis-order control for Drotar-Dobes: the same recordings with columns 0 and 1 swapped.
    cohort = COHORTS["drotar"]
    samples = cohort.reader.index_samples(cohort.root)
    rows = []
    for sample in cohort.visual_examples(samples):
        points = cohort.load(sample)
        swapped = points.copy()
        swapped[:, [0, 1]] = swapped[:, [1, 0]]
        rows.append((f"{sample.subject_id} as read", [panel(points, ())[0]]))
        rows.append((f"{sample.subject_id} transposed", [panel(swapped, ())[0]]))
    contact_sheet(rows, OUTPUT / "drotar_axis_control.png")


if __name__ == "__main__":
    main()
