# Do pen-dynamics image encodings transfer across handwriting corpora?

Code, dated protocols and aggregate results for the article *"Do Pen-Dynamics Image Encodings
Transfer Across Handwriting Corpora? A Replication Study Using Diverse Handwriting Datasets"*
(M. Gebara Jr., J. G. S. Souza, I. S. Wiese, A. F. R. Cordeiro, Y. M. G. Costa, Á. Sánchez),
submitted to *Applied Sciences* (MDPI).

The study takes the pseudodynamic minimap, an image encoding that paints per-sample pen dynamics
(speed, pressure, tilt) along the handwritten trace, published on the PaHaW corpus at VISAPP 2027,
and asks whether its gain over the static image transfers to other corpora of the same data format:
ParkinsonHW, Zhu et al., DiaGraMo, Drotár–Dobeš and Character Trajectories, with PaHaW as the
regression control and SVC2004 as a reading and rendering check.

## What is here

| Path | Contents |
|---|---|
| [protocols/](protocols/) | the registration: one common protocol and one per corpus, each written before any metric of that corpus was computed, with dated addenda whenever the plan changed. The git history is the record of that order. |
| [protocols/screening.csv](protocols/screening.csv) | the 27 screened corpora, one row each, with the reason for every rejection |
| [src/pdhms_restart/](src/pdhms_restart/) | the pipeline: renderers, LPQ descriptor, nested cross-validation, participant-level fusion, spatial controls, kinematic features, statistics; one reader per corpus (`data_<corpus>.py`) |
| [scripts/](scripts/) | the runners, numbered in order of execution; see [scripts/README.md](scripts/README.md) |
| [tests/](tests/) | the test suite |
| [RESULTS.md](RESULTS.md), [RESULTS-tables.md](RESULTS-tables.md) | aggregate results, corpus by corpus |
| [reference/](reference/) | read-only material: the dataset survey with SHA-256 checksums, the prior DiaGraMo study and its scripts |

## What is not here

The recordings. They belong to their providers and are obtained from them; the routes are in the
article's Data Availability Statement and in [reference/LEVANTAMENTO_DATASETS.md](reference/LEVANTAMENTO_DATASETS.md),
and [data/README.md](data/README.md) says where each archive is extracted. Run outputs (`runs/`) and
per-participant predictions are not published.

## Environment

Python 3.13 or later; PyTorch only for the frozen-backbone arms.

```
python -m venv .venv
.venv/bin/python -m pip install numpy pandas scipy scikit-learn pillow matplotlib openpyxl joblib threadpoolctl
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m pytest -q
```

## Rules the study kept

1. Every preprocessing, label, task and partition decision was written in a protocol before any
   metric was read; a change of course is a dated addendum, never a rewrite.
2. The participant is the unit: all recordings of a participant stay in the same fold.
3. Normalisation is within each recording (5th/95th percentiles), with no dataset statistic and no
   class information reaching the renderer.
4. Every choice of encoding is made inside the training folds; no gain counts without fresh seeds.
