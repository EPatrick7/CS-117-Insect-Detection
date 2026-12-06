# INSECT12C

Everton Tetila and colleagues collected 1,800 photos of pests on soybean plants. We used their photos and bounding-box labels. We treat all 12 pest categories as one class, `insect`. [Original dataset](https://github.com/EvertonTetila/INSECT12C-Dataset/tree/ffa37d73b7a0bece6385236b336ab4c36497bc27) · [Paper](https://doi.org/10.1016/j.atech.2024.100405)

## Fixed splits

We set aside ten photos for the smoke test and three photos without timestamps. We split the remaining 1,787 photos into training, validation, and test.

| Folder | Photos | Labeled insects |
| --- | ---: | ---: |
| Training (`train/`) | 1,497 | 2,310 |
| Validation (`val/`) | 150 | 219 |
| Test (`test/`) | 140 | 208 |
| Set aside (`reserve/`) | 13 | 21 |

These counts describe the current labels. We assigned whole capture groups to splits before the reported experiments. The three-epoch check-in and both original 100-epoch runs used the same photo assignments. Each run started from stock weights.

## Label corrections

Each photo has a YOLO text file and an XML file with its labeled boxes. William compared the two formats and corrected four training photos. [Correction commit](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/4630e48)

- `img182`: The YOLO label was missing an insect. We copied its box from the XML.
- `img528`: The XML was missing a second insect. We copied its box from the YOLO label.
- `img631`: A box had zero width. We removed it.
- `img824`: The two files gave different coordinates for one box. We changed the YOLO label to match the XML.

We also converted the existing XML for `img1146` into its missing YOLO label during the [split revision](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/95b40e7).

The original mosaic-on and mosaic-off 100-epoch runs started before the four corrections above. Their saved checkpoints and results preserve that history. Training again with the current labels can produce different scores. The later augmentation experiments and grid search use the corrected labels. The validation and test labels did not change in the four-photo correction.

The [historical label files](../historical_labels/README.md) preserve the three YOLO text files that changed.
The `src.train_experiment` command uses those versions for the check-in and the two original combined runs.
It creates separate copies for training and keeps the current dataset unchanged.

## How we grouped the photos

We grouped consecutive photos from the same camera model and day when they were at most 60 seconds apart. We also joined groups when the photos or insect crops showed a visual match. The ten smoke-test photos stayed in `reserve/`. Related photos among the active 1,787 went into training.

We split whole groups with seed 117 and balanced labeled insect counts by species. Training and test each contain all 12 categories. Validation contains 11. [Visual matches](visual_group_links.csv)

## Using the data

The [check-in notebook](../../src/notebooks/02_stock_insect_baseline.ipynb) reads the split folders directly. The labels retain their original [species IDs](classes.txt). The training and evaluation code uses `single_cls=True` to treat them as one class. The [dataset configuration](../../insect12c.yaml) points to the fixed folders.

From the repository root, run `python -m src.quick_run --retrain` for a new three-epoch run.
It uses the full training split and the best saved grid-search settings.
See the [run instructions](../../README.md) for setup and outputs.
The older [training script](../../src/finetune.py) also accepts this split with `--data insect12c.yaml --single-cls`.
