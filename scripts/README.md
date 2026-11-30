# Runners

Numbered in execution order. Each takes an optional list of cohort names
(`svc2004`, `chartraj`, `parkinsonhw`, `zhu`, `drotar`, `diagramo`, `pahaw`); with none it runs
every cohort.
All paths, seeds, the SVM grid and the cohort registry live in [`common.py`](common.py);
[`stats.py`](stats.py) is the participant-level bootstrap and randomisation, copied unchanged
from the DiaGraMo study.

| script | what it does | writes under `runs/<cohort>/` |
|---|---|---|
| `h0_visual_check.py` | contact sheets per cohort, plus the axis-order control | `../visual_check/` |
| `h1_render_features.py` | audit, render every declared variant (V0 and V3), LPQ, build and checksum both split sets | `audit/`, `images/`, `features/`, `splits/` |
| `h2_encodings.py` | **E1** — independent nested SVM per encoding, geometry and task | `e1_encodings/` |
| `h3_selection_controls.py` | **E2** — training-only encoding selection and the two spatial controls | `e2_selection/` |
| `h4_baseline_features.py` | 83 kinematic attributes and frozen ResNet18 embeddings | `features/` |
| `h5_competitive.py` | **E3** — the four competitive pipelines on identical folds | `e3_competitive/` |
| `h6_confirm.py` | **E4** — the same arms plus the geometry-selection arms on fresh splits | `e4_confirmation/` |
| `h7_report.py` | assembles every summary into Markdown tables | prints to stdout |
| `a1_parkinsonhw_source.py` | ParkinsonHW addendum A — acquisition-source control | `a1_source_among_pd/`, `a2_within_hw_dataset/` |
| `a2_parkinsonhw_nuisance.py` | addenda B/C — what capture alone reaches, on three sub-cohorts | `b1_*/` |
| `a3_parkinsonhw_clean.py` | addendum C2 — the clean sub-cohort on confirmation splits | `c2_clean_confirmation/` |
| `a4_capture_floor.py` | addendum D — the capture-artefact floor, in every cohort | `d1_capture_floor/` |
| `v1_svc2004_check.py` | reader and renderer verification, writer-independent | `v1_verification/` |
| `v2_pahaw_control.py` | regression control on PaHaW, T2–T4 and all eight tasks | `v2_control_t234*/`, `e4_confirmation/` |
| `x1_chartraj_extract.py` | materialises UCI Character Trajectories as one recording per sample | `data/chartraj/samples/` |
| `x2_diagramo_tasksets.py` | the graphomotor-vs-writing contrast inside DiaGraMo | `e3_*/`, `e4_*/` |
| `x3_paper_tables.py` | emits the LaTeX tables of the paper from the runs, plus the screening funnel from `protocols/screening.csv` | `tables/` in the paper repo |
| `x4_chartraj_multiclass.py` | addendum A of the character protocol: all 20 classes at once | `x4_multiclass/` |
| `x5_diagramo_floor_controls.py` | addendum B: capture floor and spatial controls per DiaGraMo task set | `d1_floor_*/`, `e2_*/` |
| `x7_diagramo_resnet_controls.py` | addendum C: the spatial controls described by the frozen ResNet18 | `e5_resnet_controls_*/` |
| `x8_null_channel_probe.py` | addendum E: channels that carry nothing, through the same renderer | `n1_null_*/` |
| `x9_within_descriptor.py` | addendum F: the bare trace under each descriptor, every cohort, confirmation splits | `f1_within_descriptor*/` |
| `m1_across_cohorts.py` | addendum H: the six margins as one dataset of six estimates | `across_cohorts/` |
| `m2_task_level.py` | addendum I: the thirty task slots, equivalence against a fixed margin, the task property within cohorts | `task_level/` |
| `x10_editor_package.py` | not a pipeline step: the title, abstract and letter the guest editor needs, checked against the paper | `docs/outbox/`, outside git |
| `x6_paper_figure.py` | composes the paper's example figure from already-rendered images | `figures/` in the paper repo |

A full run from a clean checkout:

```powershell
.venv\Scripts\python scripts\h1_render_features.py
```

```powershell
.venv\Scripts\python scripts\h2_encodings.py; .venv\Scripts\python scripts\h3_selection_controls.py; .venv\Scripts\python scripts\h4_baseline_features.py
```

```powershell
.venv\Scripts\python scripts\h5_competitive.py; .venv\Scripts\python scripts\h6_confirm.py
```

```powershell
.venv\Scripts\python scripts\a1_parkinsonhw_source.py; .venv\Scripts\python scripts\a2_parkinsonhw_nuisance.py; .venv\Scripts\python scripts\a3_parkinsonhw_clean.py
```

```powershell
.venv\Scripts\python scripts\a4_capture_floor.py
```

```powershell
.venv\Scripts\python scripts\v1_svc2004_check.py; .venv\Scripts\python scripts\v2_pahaw_control.py
```

```powershell
.venv\Scripts\python scripts\x2_diagramo_tasksets.py; .venv\Scripts\python scripts\x5_diagramo_floor_controls.py
```

```powershell
.venv\Scripts\python scripts\x4_chartraj_multiclass.py
```

```powershell
.venv\Scripts\python scripts\x7_diagramo_resnet_controls.py
```

```powershell
.venv\Scripts\python scripts\x8_null_channel_probe.py zhu
```

```powershell
.venv\Scripts\python scripts\x9_within_descriptor.py
```

```powershell
.venv\Scripts\python scripts\h7_report.py > RESULTS-tables.md; .venv\Scripts\python scripts\x3_paper_tables.py; .venv\Scripts\python scripts\x6_paper_figure.py
```

Character Trajectories has to be materialised once before `h1` can read it:

```powershell
.venv\Scripts\python scripts\x1_chartraj_extract.py
```

The two aggregation layers fit nothing. They read prediction files the earlier steps archived,
so they can be re-run at any time and each prints a regression control against the value the
run it re-analyses had already stored:

```powershell
.venv\Scripts\python scripts\m1_across_cohorts.py
.venv\Scripts\python scripts\m2_task_level.py
```
