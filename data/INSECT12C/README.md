# INSECT12C

Everton Tetila and colleagues collected 1,800 photos of pests on soybean plants. We used their photos and boxes and counted all 12 pest categories as one class, `insect`. [Original dataset](https://github.com/EvertonTetila/INSECT12C-Dataset/tree/ffa37d73b7a0bece6385236b336ab4c36497bc27) · [Paper](https://doi.org/10.1016/j.atech.2024.100405)

We set aside 10 photos for the smoke test. Three more had no timestamp. We split the rest into training, validation, and test.

| Folder | Photos | Labeled insects |
| --- | ---: | ---: |
| Training (`train/`) | 1,497 | 2,310 |
| Validation (`val/`) | 150 | 219 |
| Test (`test/`) | 140 | 208 |
| Set aside (`reserve/`) | 13 | 21 |

We assigned whole capture groups to training, validation, or test before the reported experiments. The three-epoch check-in and both 100-epoch runs started from stock weights and used these fixed photo assignments.

## Label fixes

Each photo has a YOLO text file and an XML file describing its labeled boxes. We checked the two formats against each other to correct four training photos. [Label corrections](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/4630e48)

- `img182` was missing an insect in its YOLO label. We copied the box from the XML.
- `img528` was missing a second insect in its XML. We copied the box from the YOLO label.
- `img631` had a box with zero width. We removed it.
- `img824` had different coordinates for the same box in the two files. We updated the YOLO text file to match the XML.

We also converted the existing XML for `img1146` into its missing YOLO label.

<details>
<summary>How we grouped the photos</summary>

We grouped consecutive photos taken with the same camera model on the same day when they were at most 60 seconds apart. We also joined groups when the photos or insect crops showed a visual match. The ten smoke-test photos stayed in `reserve/`. Related photos among the active 1,787 went into training. We split whole groups with seed 117 and balanced the labeled insect counts by species. Training and test each cover all 12 categories. Validation covers 11. [Visual matches](visual_group_links.csv)

The [notebook](../../02_stock_insect_baseline.ipynb) reads the folders above. The labels keep their original [species IDs](classes.txt). To train on the grouped split with [the training script](../../scripts/finetune.py), pass `--data insect12c.yaml --single-cls` from the repository root. [Dataset configuration](../../insect12c.yaml)

</details>
