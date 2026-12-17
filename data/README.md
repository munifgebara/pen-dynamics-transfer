# data/ — where the corpora are extracted

Nothing in this folder is versioned except this README. The recordings are third-party data and are
not redistributed here; obtain each archive from its provider (see the article's Data Availability
Statement) and check it against the SHA-256 listed in `../reference/LEVANTAMENTO_DATASETS.md`.

Extract each corpus into its own subfolder, without mixing them and without running anything from
inside them:

```
data/
├── parkinsonhw395/     <- ParkinsonHW, UCI dataset 395
├── parkinsonhw358/     <- ParkinsonHW, UCI dataset 358 (earlier edition, duplicate check only)
├── zhu2025/            <- Zhu et al. 2025, PLOS ONE Supporting Information S2
├── diagramo/           <- DiaGraMo, Zenodo record 21236910
├── drotar/             <- Drotár–Dobeš, with the inner ZIP in drotar/raw/
├── newhandpd/          <- NewHandPD healthy and patient signals
└── svc2004/            <- SVC2004 Task 2
```

These are the names `scripts/common.py` expects. The Drotár–Dobeš archive contains a ZIP inside the
ZIP: extract `dataSciRep_public.zip` into `data/drotar/raw/`, so that
`data/drotar/raw/dataSciRep_public/user00006/session00001/…svc` exists.

The UCI 358 edition of ParkinsonHW is extracted only for the duplicate check recorded in
`protocols/PROTOCOL-parkinsonhw.md`; **it enters no cohort** (35 of its 40 files are byte-identical
to files of the 395 edition).

The earlier DiaGraMo study expected the path
`data/DiaGraMo-project/data/raw_data/handwriting_data/data_SVC/`; to reuse those scripts unchanged,
keep that layout inside `data/diagramo/`.

PaHaW, the corpus of the original result, is obtained from its authors under their licence
agreement and serves as the regression control: any change to the pipeline must keep reproducing
the published numbers on it.
