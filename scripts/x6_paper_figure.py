"""Compose the paper's example figure from images the renderers already wrote.

Nothing is re-rendered here: the panels are read straight out of `runs/<cohort>/images/`, so the
figure cannot show a rendering the experiments did not use. Three columns, one per regime of
\\cref{sec:when}, and two rows: the bare trace above, the speed minimap below.

Participant identifiers are deliberately not drawn. The recordings belong to patients and children
and the figure makes no claim about any individual, so the panels carry only the task.

    .venv/Scripts/python scripts/x6_paper_figure.py
"""

from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT  # noqa: E402


OUT = ROOT / "paper" / "figures" / "examples.png"

#: (column heading, cohort, task directory, recording stem). Chosen for legibility only: the
#: first recording of each task in alphabetical order, so no panel is picked for how it looks.
PANELS = (
    ("shape imposed\n(phone, spiral)", "zhu", "task_01"),
    ("shape imposed\n(tablet, spiral)", "diagramo", "task_04"),
    ("shape chosen\n(tablet, copied text)", "diagramo", "task_14"),
)
ROWS = (("bare trace", "V0_static"), ("speed minimap", "V0_speed"))

TILE = 300
PAD = 10
HEADER = 54
LABEL = 124


def first_image(cohort: str, encoding: str, task: str) -> Image.Image:
    folder = ROOT / "runs" / cohort / "images" / encoding / task
    candidates = sorted(folder.glob("*.png"))
    if not candidates:
        raise SystemExit(f"no rendered images in {folder}")
    return Image.open(candidates[0]).convert("RGB").resize((TILE, TILE), Image.LANCZOS)


def font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    width = LABEL + len(PANELS) * (TILE + PAD) + PAD
    height = HEADER + len(ROWS) * (TILE + PAD) + PAD
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    heading = font(15)
    side = font(15)

    for column, (title, cohort, task) in enumerate(PANELS):
        x = LABEL + column * (TILE + PAD)
        draw.multiline_text(
            (x + TILE // 2, 6), title, fill="black", font=heading, anchor="ma", align="center"
        )
        for row, (_, encoding) in enumerate(ROWS):
            y = HEADER + row * (TILE + PAD)
            canvas.paste(first_image(cohort, encoding, task), (x, y))
            draw.rectangle([x, y, x + TILE - 1, y + TILE - 1], outline=(190, 190, 190))

    for row, (name, _) in enumerate(ROWS):
        y = HEADER + row * (TILE + PAD) + TILE // 2
        draw.text((LABEL - 12, y), name, fill="black", font=side, anchor="rm")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print(f"wrote {OUT.relative_to(ROOT)} ({canvas.width}x{canvas.height})")


if __name__ == "__main__":
    main()
