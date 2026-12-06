# Labels used by the original training runs

These three YOLO label files are copied exactly from commit
`801f2e8fc09c5b1fa5f42d0d5b56e6bf7201f7ec`, the parent of the label-correction
commit `4630e48affddd663a9d1b6f097e35d6e3829f8e7`. They restore the labels used
by the three-epoch check-in and the original two 100-epoch combined runs.
`provenance.json` records the original paths and file hashes.

The correction involved four photos, but only `img182.txt`, `img631.txt`, and
`img824.txt` changed YOLO annotations. The `img528` correction changed its XML
annotation only. All other current training YOLO labels match this revision.

`python -m src.train_experiment --experiment combined-all` creates a separate
training dataset under `runs/reproduction/`, links or copies the current images,
and copies these three labels over the corresponding historical copies.
The current dataset remains unchanged. The five isolated augmentation recipes
use the corrected current labels.
