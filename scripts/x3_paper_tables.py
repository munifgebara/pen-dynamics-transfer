"""Emit the LaTeX tables of `paper/main.tex` from what the runners wrote.

Same contract as `h7_report.py`, different output format: nothing here recomputes a metric, so
a table in the paper cannot drift from the run that produced it. Each table is written to its
own file under `paper/tables/` and pulled in with `\\input`.

Two editorial decisions are implemented here rather than in prose, because a reader of the table
would otherwise be misled:

* **ParkinsonHW is read on its clean sub-cohort.** Addendum B1/C1 of its protocol showed that the
  sampling period separates the `hw_dataset` PD recordings from everything else, so the full
  76-participant release is not a usable endpoint. The row therefore comes from
  `c2_clean_confirmation` -- 36 PD from `new_dataset` plus the 15 controls -- and says so.
* **No headroom-normalised column.** A gain divided by `1 - static` is arithmetically fine in the
  middle of the range and absurd at the top: on Character Trajectories a +0.015 gain over a 0.982
  baseline becomes "79% of the headroom", which reads as a strong effect in the one cohort built
  to show a null. The normalisation is discussed in the text for the two cohorts where it is
  meaningful and is kept out of the headline table.

    .venv/Scripts/python scripts/x3_paper_tables.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import COHORTS, DIAGRAMO_TASK_SETS, ROOT, load_json  # noqa: E402


TABLES = ROOT / "paper" / "tables"

#: Fixed description per cohort. Counts are never written here; they come from the run.
DESCRIPTION = {
    "pahaw": ("PaHaW", "stylus, tablet", "full", "mixed", "reference"),
    "parkinsonhw": ("ParkinsonHW$^{\\dagger}$", "stylus, tablet", "x, y, p, grip",
                    "fixed by task", "Parkinson"),
    "zhu": ("Zhu et al.", "finger, phone", "x, y only", "fixed by task", "Parkinson"),
    "drotar": ("Drot\\'ar--Dobe\\v{s}", "stylus, tablet", "full", "chosen by writer", "dysgraphia"),
    "diagramo": ("DiaGraMo", "stylus, Cintiq", "full", "both", "handwriting difficulty"),
    "svc2004": ("SVC2004", "stylus, tablet", "full", "copied by forger", "signature"),
    "chartraj": ("Char.\\ Trajectories", "stylus, tablet", "x, y, force",
                 "\\textbf{is} the label", "character"),
}
#: Order of the headline table. The cohorts table adds SVC2004, which has no participant
#: endpoint and so no row in the headline.
ORDER = ("parkinsonhw", "zhu", "diagramo", "drotar", "pahaw", "chartraj")
COHORT_ORDER = ORDER + ("svc2004",)

#: Where each cohort's headline numbers and floor live. ParkinsonHW reports both from the clean
#: sub-cohort run; every other cohort has the floor in its own step.
SOURCE = {name: ("e4_confirmation", "d1_capture_floor") for name in DESCRIPTION}
SOURCE["parkinsonhw"] = ("c2_clean_confirmation", "c2_clean_confirmation")

#: Addendum F: the same confirmation splits, with each descriptor's own bare-trace baseline
#: beside its own minimap arm. ParkinsonHW again reports from the clean sub-cohort.
WITHIN = {name: "f1_within_descriptor" for name in DESCRIPTION}
WITHIN["parkinsonhw"] = "f1_within_descriptor_clean"


def tabular(
    header: list[str],
    rows: list[list[str]],
    spec: str,
    caption: str,
    label: str,
    groups: str = "",
    width: str = "wide",
) -> str:
    """One table.

    ``groups`` is an optional spanning row printed above the column names. ``width`` is how the
    table is fitted, because a one-column ICML float silently overprints the text beside it
    rather than shrinking: ``wide`` spans both columns (``table*``), ``tight`` stays in one
    column with the inter-column padding cut, and ``plain`` is a one-column table that already
    fits. Every table here was checked against the log: none may leave an overfull box.
    """

    env = "table*" if width == "wide" else "table"
    size = "\\footnotesize" if width == "tight" else "\\small"
    pad = "\\setlength{\\tabcolsep}{2.5pt}\n" if width == "tight" else ""
    body = " \\\\\n".join(" & ".join(row) for row in rows)
    return (
        "\\begin{" + env + "}[t]\n\\caption{" + caption + "}\n\\label{" + label + "}\n"
        "\\vskip 0.1in\n\\begin{center}\n" + pad + "\\begin{" + size.lstrip("\\") + "}\n"
        "\\begin{tabular}{" + spec + "}\n\\toprule\n" + groups
        + " & ".join(header) + " \\\\\n\\midrule\n" + body + " \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{" + size.lstrip("\\") + "}\n\\end{center}\n"
        "\\vskip -0.1in\n\\end{" + env + "}\n"
    )


def summary(cohort_name: str, step: str) -> pd.DataFrame | None:
    path = COHORTS[cohort_name].step_dir(step) / "summary.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return frame if "arm" in frame.columns else None


def audit(cohort_name: str) -> dict | None:
    path = COHORTS[cohort_name].step_dir("audit") / "h1_summary.json"
    return load_json(path) if path.exists() else None


def score(frame: pd.DataFrame | None, arm: str) -> float | None:
    if frame is None:
        return None
    row = frame[frame.arm == arm]
    return float(row.participant_macro_f1.iloc[0]) if len(row) else None


def fmt(value: float | None, digits: int = 3) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def signed(value: float | None) -> str:
    if value is None:
        return "--"
    return "$" + ("+" if value >= 0 else "") + f"{value:.3f}" + "$"


def best_minimap(frame: pd.DataFrame | None) -> float | None:
    return max(
        (value for value in (score(frame, "lpq_selected"), score(frame, "resnet18_selected"))
         if value is not None),
        default=None,
    )


def best_minimap_arm(frame: pd.DataFrame | None) -> str | None:
    """Which of the two minimap arms the headline row reports, by name."""

    pairs = [(name, score(frame, name)) for name in ("lpq_selected", "resnet18_selected")]
    usable = [(name, value) for name, value in pairs if value is not None]
    return max(usable, key=lambda pair: pair[1])[0] if usable else None


def within_margin(cohort_name: str, arm: str | None = None) -> tuple[float | None, str | None]:
    """The reported margin measured against the bare trace under the *same* descriptor.

    Addendum F. The headline $\\Delta$ takes the best minimap arm over the LPQ static trace, so
    whenever the best arm is the backbone's it adds a change of descriptor to a change of
    channel. This returns the margin of that same best arm over its own descriptor's static
    baseline, and which descriptor that was, so the table can print both. ``arm`` names the arm
    the headline row reports, so the two columns cannot end up describing different arms; with
    none given, the better of the two minimap arms in this run is used.
    """

    frame = summary(cohort_name, WITHIN[cohort_name])
    if frame is None:
        return None, None
    arm = arm or best_minimap_arm(frame)
    if arm is None:
        return None, None
    descriptor = "resnet18" if arm.startswith("resnet18") else "lpq"
    bare, minimap = score(frame, f"{descriptor}_static"), score(frame, arm)
    if bare is None or minimap is None:
        return None, None
    return minimap - bare, descriptor


def counts_of(cohort_name: str) -> tuple[str, str]:
    """Units and recordings, preferring the run that produced the reported numbers."""

    path = COHORTS[cohort_name].step_dir(SOURCE[cohort_name][0]) / "cohort.json"
    if path.exists():
        counts = load_json(path)
        split = " / ".join(str(value) for _, value in sorted(counts["participants"].items()))
        return f"{sum(counts['participants'].values())} ({split})", str(counts["recordings"])
    info = audit(cohort_name)
    if info is None:
        return "--", "--"
    split = " / ".join(str(value) for _, value in sorted(info["participants_by_label"].items()))
    return f"{info['participants']} ({split})", str(info["recordings"])


def cohorts_table() -> str:
    rows = []
    for name in COHORT_ORDER:
        title, instrument, channels, shape, _ = DESCRIPTION[name]
        units, recordings = counts_of(name)
        rows.append([title, instrument, channels, shape, units, recordings])
    return tabular(
        ["cohort", "instrument", "channels", "shape", "units", "recordings"],
        rows,
        "llllrr",
        "The cohorts analysed. \\emph{Shape} is whether the produced figure carries the label, "
        "which \\cref{sec:when} argues is what decides the outcome. \\emph{Units} are "
        "participants, the parenthesis giving the class split, except in the two non-clinical "
        "cohorts, where the unit is the recording: one writer in Character Trajectories, and "
        "both classes per writer in SVC2004. The Character Trajectories row is the three "
        "character pairs its protocol declares; the 20-class problem of \\cref{sec:results} "
        "uses all $2{,}858$ recordings. $^{\\dagger}$ParkinsonHW is reported on the only "
        "sub-cohort its acquisition artefact leaves usable --- 36 patients from the second "
        "release plus the 15 controls, of 76 --- and \\cref{sec:floor} explains why.",
        "tab:cohorts",
    )


def headline_table() -> str:
    rows = []
    for name in ORDER:
        step, floor_step = SOURCE[name]
        confirmation = summary(name, step)
        if confirmation is None:
            continue
        static = score(confirmation, "lpq_static")
        best = best_minimap(confirmation)
        kinematic = score(confirmation, "kinematic83")
        floor = score(summary(name, floor_step), "capture_artifact")
        gain = None if best is None or static is None else best - static
        margin = None if best is None or floor is None else best - floor
        within, _ = within_margin(name, best_minimap_arm(confirmation))
        rows.append(
            [
                DESCRIPTION[name][0],
                fmt(static),
                fmt(best),
                signed(gain),
                signed(within),
                fmt(kinematic),
                fmt(floor),
                signed(margin),
            ]
        )
    return tabular(
        ["cohort", "static", "minimap", "$\\Delta$", "$\\Delta_w$", "kinem.", "floor",
         "$\\Delta_\\phi$"],
        rows,
        "lrrrrrrr",
        "Macro F1 at the unit level on the confirmation splits, which no model or encoding choice "
        "ever saw. $\\Delta$ is the best minimap arm over the LPQ static trace --- the comparison "
        "every experiment here was built on --- and where the best arm is the ResNet18 one it "
        "also changes descriptor. $\\Delta_w$ is that same arm against the bare trace under its "
        "\\emph{own} descriptor (\\cref{tab:within}), the part of $\\Delta$ attributable to the "
        "encoding. \\emph{kinem.} is the 83 kinematic and pressure attributes from the same "
        "signals; \\emph{floor} is the two-number acquisition classifier of \\cref{sec:floor}, "
        "which contains no handwriting. $\\Delta_\\phi$, the margin over that floor, is the "
        "quantity that carries evidence: the score alone does not.",
        "tab:headline",
    )


def within_table() -> str:
    """Addendum F: both descriptors, each with its own bare-trace baseline."""

    rows = []
    for name in ORDER:
        frame = summary(name, WITHIN[name])
        if frame is None:
            continue
        lpq_bare, lpq_map = score(frame, "lpq_static"), score(frame, "lpq_selected")
        res_bare, res_map = score(frame, "resnet18_static"), score(frame, "resnet18_selected")
        delta = None if None in (lpq_bare, res_bare) else res_bare - lpq_bare
        rows.append(
            [
                DESCRIPTION[name][0],
                fmt(lpq_bare),
                fmt(lpq_map),
                signed(None if None in (lpq_bare, lpq_map) else lpq_map - lpq_bare),
                fmt(res_bare),
                fmt(res_map),
                signed(None if None in (res_bare, res_map) else res_map - res_bare),
                signed(delta),
            ]
        )
    return tabular(
        ["cohort", "static", "minimap", "$\\Delta$", "static", "minimap", "$\\Delta$",
         "descr."],
        rows,
        "lrrrrrrr",
        "Each descriptor against its own bare trace, on the confirmation splits: the first three "
        "columns LPQ, the next three the frozen ResNet18, each $\\Delta$ a minimap arm minus the "
        "static trace \\emph{under the same descriptor and model grid}. \\emph{descr.}\\ is the "
        "remaining ingredient of the headline margin --- the identical bare trace, read by the "
        "backbone instead of by LPQ. Only the backbone's static arm is new; the other three "
        "reproduce \\cref{tab:headline} exactly, on the same splits. Hypotheses, thresholds and "
        "the cohorts that can decompose into anything were registered before the run "
        "(addendum~F).",
        "tab:within",
        groups=(
            " & \\multicolumn{3}{c}{LPQ} & \\multicolumn{3}{c}{frozen ResNet18} & \\\\\n"
            "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n"
        ),
    )


def controls_table() -> str:
    """The controls run carries its own static baseline, so the table is self-contained.

    Reporting the control scores next to a gain measured on the confirmation splits would mix two
    runs: the control step is a screening-split run, and on ParkinsonHW it is the full release
    rather than the clean sub-cohort of the headline table. Both baselines therefore come from
    `static:authentic` inside the same step, and the caption says which cohort each row is.
    """

    rows = []
    for name in ORDER:
        frame = summary(name, "e2_selection")
        if frame is None:
            continue
        static = score(frame, "static:authentic")
        selected = score(frame, "selected:authentic")
        shift = score(frame, "selected:circular_shift")
        permutation = score(frame, "selected:joint_permutation")
        if selected is None:
            continue
        # The dagger of the headline table marks the clean sub-cohort; this step is the full
        # release, so the mark must not be carried over here.
        title = DESCRIPTION[name][0].replace("$^{\\dagger}$", "$^{\\ddagger}$")
        rows.append(
            [
                title,
                fmt(static),
                fmt(selected),
                fmt(shift),
                fmt(permutation),
                signed(None if static is None or selected is None else selected - static),
            ]
        )
    return tabular(
        ["cohort", "static", "minimap", "shift", "permuted", "$\\Delta$"],
        rows,
        "lrrrrr",
        "Spatial controls on the LPQ selection arm. Both destroy only the correspondence between "
        "position along the stroke and signal value, leaving the ink, the contact mask and every "
        "per-stroke marginal identical. Every column is from the same screening-split run, so "
        "each control reads directly against the \\emph{static} baseline beside it: in the two "
        "cohorts with a gain, both return the minimap to that baseline. $^{\\ddagger}$This step "
        "predates the sub-cohort restriction and runs on the full ParkinsonHW release, so its "
        "scores are not comparable with \\cref{tab:headline}; the comparison that matters is "
        "within the row.",
        "tab:controls",
        width="tight",
    )


def diagramo_table() -> str:
    names = {"all14": "all 14 tasks", "graphomotor": "graphomotor (10)", "writing": "writing (4)"}
    rows = []
    for key in DIAGRAMO_TASK_SETS:
        step = "e4_confirmation" if key == "all14" else f"e4_{key}"
        floor_step = "d1_capture_floor" if key == "all14" else f"d1_floor_{key}"
        frame = summary("diagramo", step)
        if frame is None:
            continue
        floor_frame = summary("diagramo", floor_step)
        static = score(frame, "lpq_static")
        best = best_minimap(frame)
        rows.append(
            [
                names[key],
                fmt(static),
                fmt(score(frame, "lpq_selected")),
                fmt(score(frame, "resnet18_selected")),
                signed(None if best is None or static is None else best - static),
                fmt(score(floor_frame, "capture_artifact")),
                fmt(score(floor_frame, "acquisition_nuisance")),
            ]
        )
    return tabular(
        ["task set", "static", "LPQ", "ResNet18", "$\\Delta$ best", "floor", "nuisance"],
        rows,
        "lrrrrrr",
        "The contrast inside DiaGraMo: the same children, the same tablet, the same session. Ten "
        "tasks impose the target figure, four do not, and the direction was registered before the "
        "splits were drawn. It came out backwards, and the \\emph{nuisance} column --- six "
        "acquisition descriptors, no handwriting in them --- shows why that outcome cannot be "
        "read as evidence about pen dynamics.",
        "tab:diagramo",
        width="wide",
    )


def signature_table() -> str:
    path = COHORTS["svc2004"].step_dir("v1_verification") / "summary.csv"
    if not path.exists():
        return ""
    frame = pd.read_csv(path)
    rows = [
        [row.encoding, f"{row.macro_f1:.3f}", f"{row.accuracy:.3f}", f"{row.roc_auc:.3f}"]
        for row in frame.itertuples()
    ]
    return tabular(
        ["encoding", "macro F1", "accuracy", "ROC AUC"],
        rows,
        "lrrr",
        "SVC2004 skilled-forgery verification, writer-independent, single held-out split. "
        "Reported apart from \\cref{tab:headline} because this cohort has no participant "
        "endpoint and no acquisition floor: a forger and a genuine signer are not two groups of "
        "people. It is the cleanest case of a label the shape cannot carry, since the forgery "
        "copies the shape on purpose, and the static trace sits at chance while every encoding "
        "that carries a signal scores above it. A single split carries no interval, so the "
        "smallest of those margins should not be read as established.",
        "tab:signature",
        width="plain",
    )


#: Addendum G: the split-to-split spread of each cohort's reported margin, over twenty fresh
#: master seeds with the arm held fixed. ParkinsonHW is read on the clean sub-cohort here too,
#: so its row comes from the `-clean` variant of the study and the full release goes in the
#: caption as the number it is -- measured, and not an endpoint this paper reports.
SPLIT_NOISE = {name: name for name in DESCRIPTION}
SPLIT_NOISE["parkinsonhw"] = "parkinsonhw-clean"

#: Which descriptor each fixed arm belongs to. The arm identity itself is in the addendum; what
#: a reader of this table needs is which of the two descriptors carries it.
DESCRIPTOR_OF = {"lpq_selected": "LPQ", "resnet18_selected": "ResNet18"}


def splitnoise_table() -> str:
    path = ROOT / "runs" / "addendum_g_table.csv"
    if not path.exists():
        return ""
    frame = pd.read_csv(path).set_index("cohort")
    rows, full = [], None
    for name in ORDER:
        key = SPLIT_NOISE[name]
        if key not in frame.index:
            continue
        row = frame.loc[key]
        rows.append([
            DESCRIPTION[name][0],
            DESCRIPTOR_OF.get(str(row["arm"]), str(row["arm"])),
            signed(float(row["reported_delta"])),
            signed(float(row["seed_mean"])),
            f"{float(row['seed_sd']):.3f}",
            f"[{signed(float(row['p05']))}, {signed(float(row['p95']))}]",
            f"{float(row['half_width']):.3f}",
        ])
    if not rows:
        return ""
    if "parkinsonhw" in frame.index:
        full = float(frame.loc["parkinsonhw", "half_width"])
    extra = (
        f" $^{{\\dagger}}$As in \\cref{{tab:headline}}, \\textsc{{ParkinsonHW}} is read on its "
        f"clean sub-cohort; the full release, which \\cref{{sec:floor}} excludes, measures "
        f"{full:.3f}." if full is not None else ""
    )
    return tabular(
        ["cohort", "descriptor", "reported $\\Delta$", "seed mean", "sd", "5th--95th",
         "half-width"],
        rows,
        "llrrrcr",
        "Split noise, measured rather than assumed (Addendum G). The confirmation design re-run "
        "on twenty fresh master seeds per cohort, features reused so that only the fold "
        "assignment varies, and the minimap arm held at the one that cohort's confirmation "
        "reported so that no seed can re-select it. \\emph{Half-width} is half the 5th--95th "
        "interval, which is the quantity the $\\pm 0.03$ band of \\cref{sec:protocol} asserts "
        "without measuring: it is too narrow on \\textsc{Zhu} and \\textsc{ParkinsonHW} and "
        "conservative elsewhere, and it tracks the size of the smaller class rather than the "
        "cohort." + extra + " Two reported margins fall outside their own interval: "
        "\\textsc{Character Trajectories} above it by $0.001$, which 853 units make almost "
        "unavoidable, and \\textsc{Drot\\'ar--Dobe\\v{s}} below it by $0.006$, the one case with "
        "substance. The reported numbers are not replaced by any column here; the rule for "
        "reading them was fixed before the seeds ran.",
        "tab:splitnoise",
        width="wide",
    )


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, builder in (
        ("cohorts", cohorts_table),
        ("headline", headline_table),
        ("within", within_table),
        ("controls", controls_table),
        ("diagramo", diagramo_table),
        ("signature", signature_table),
        ("splitnoise", splitnoise_table),
    ):
        text = builder()
        if not text:
            print(f"skipped paper/tables/{name}.tex (no run)")
            continue
        (TABLES / f"{name}.tex").write_text(text, encoding="utf-8")
        print(f"wrote paper/tables/{name}.tex ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
