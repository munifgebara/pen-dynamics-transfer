"""Clean-room experimental pipeline for handwriting minimap signatures.

Copied from the reproducibility repository of the VISAPP 2027 paper, so not all of it is live
here. The numbered runners in `scripts/` reach, directly or transitively, only: the seven
`data_*` readers and `data`, `dynamic_image`, `evaluation`, `kinematic_features`, `lpq`,
`sampling`, `scaled_image`, `spatial_controls`, `static_image` and `transfer_features`. Every
number in the PDM2 paper comes from those plus `scripts/`.

`classical_models`, `cnn_model`, `comparison`, `competitive_selection`, `nested_selection`,
`task_fusion` and `xai` are inherited and unused here: the competitive step, the participant
fusion and the statistics were reimplemented in `scripts/h5_competitive.py` and
`scripts/stats.py` (the latter copied unchanged from the DiaGraMo study). They are kept because
they are the code that produced the VISAPP results, not because this study runs them --- so do
not read `competitive_selection.py` as the provenance of anything reported here.
"""

__version__ = "0.1.0"
