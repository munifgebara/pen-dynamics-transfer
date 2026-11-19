# Pseudodynamic minimaps on DiaGraMo (expansion study)

Exploratory extension of the VISAPP 2027 paper: the same minimap construction, LPQ + SVM
protocol and neural-network baselines, applied to children's handwriting disabilities
instead of Parkinson's disease. Nothing here is part of the submitted manuscript.

## Dataset

**DiaGraMo** — *Multimodal Czech online handwriting and cognitive data from children with and
without handwriting disabilities*, Zvončáková, Mekyska, Klocek, Mucha & Galáž (2026),
version 2, CC BY 4.0.

- Download (Zenodo, access by request): <https://zenodo.org/records/18299327>
  (DOI [10.5281/zenodo.18299326](https://doi.org/10.5281/zenodo.18299326))
- Data descriptor preprint: <https://doi.org/10.31234/osf.io/8t35e_v2>

The data are **not** versioned here. After download, extract `DiaGraMo-project.zip` so that
this path exists:

```
expansion-diagramo/data/DiaGraMo-project/data/raw_data/handwriting_data/data_SVC/
```

`data/`, `.venv/` and `runs/` are git-ignored.

## Environment

Python 3.14 (the only interpreter on the analysis machine; the original PaHaW runs used 3.13)
and PyTorch with CUDA 12.6 on an RTX 4060 Laptop GPU.

```
python -m venv .venv
.venv/Scripts/python -m pip install numpy pandas scipy scikit-learn pillow matplotlib openpyxl joblib threadpoolctl
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -e . --no-deps
```

## Layout

- `src/pdhms_restart/` — copy of the PaHaW package. Only `data.py` was rewritten (DiaGraMo
  reader, labels, unit conversion); the class codes are now `HD`/`TD` through
  `POSITIVE_LABEL`. Renderers, LPQ, SVM evaluation, spatial controls and fusion are unchanged.
- `scripts/` — DiaGraMo runners, numbered in execution order.
- `PROTOCOL.md` — decisions fixed before any model was evaluated.
- `RESULTS.md` — results, written after the runs.
