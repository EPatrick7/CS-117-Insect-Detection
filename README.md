# Finding insects on soybean leaves with YOLO-World

**UC Irvine CS 117 · Fall 2026 · Team 12**

Eric Patrick, Joshua Nunez, William Park, and Xavier Chung

**Question.** How much does fine-tuning a pretrained YOLO-World detector improve recall for insects on soybean plants? With the prompt `insect`, the stock model found **0 of 208** labeled insects on 140 held-out test photos. The three-epoch model found **155 of 208**, and the 100-epoch model trained with mosaic found **182 of 208 (87.5% recall)**. We expected about 70% recall after fine-tuning.

## Data and method

INSECT12C contains 1,800 soybean pest photos and annotations. We treated its 12 pest categories as one class, `insect`. We grouped related photos before assigning them to a split. The three reported training runs used the same photo assignments. [Dataset and split details](data/INSECT12C/README.md)

| Split | Photos | Labeled insects | Use |
| --- | ---: | ---: | --- |
| Training | 1,497 | 2,310 | Fit model weights |
| Validation | 150 | 219 | Compare runs and choose the shared checkpoint |
| Test | 140 | 208 | Evaluate the chosen approach on separate photos |
| Set aside | 13 | 21 | Ten setup photos and three without timestamps |

We compared stock YOLOv8s-WorldV2, a three-epoch check-in, and two 100-epoch runs started from the same stock weights. Both long runs used color changes, shifts, zoom, and horizontal flips. One also used mosaic, which combines four training photos. An epoch is one pass through the training set.

All reported detection counts use the prompt `insect`, 640-pixel inputs, and a confidence cutoff of 0.25. YOLO removes duplicate predictions at IoU 0.45. A remaining box counts as a find when it matches one labeled insect at IoU 0.50 or higher. IoU measures how much two boxes overlap. **Recall** is the fraction of labeled insects found. A **false alarm** is a predicted box without a match.

## Results

| Model | Validation recall (found / 219) | Validation false alarms | Test recall (found / 208) | Test false alarms |
| --- | ---: | ---: | ---: | ---: |
| Stock YOLO-World, no fine-tuning | 0.0% (0) | 0 | 0.0% (0) | 0 |
| Three-epoch check-in | 69.9% (153) | 38 | 74.5% (155) | 35 |
| 100 epochs, mosaic off | 79.9% (175) | 32 | 80.8% (168) | 20 |
| 100 epochs, mosaic on | 86.8% (190) | 46 | 87.5% (182) | 26 |

The first row is the off-the-shelf baseline on the **same splits** as the trained models. The stock test result comes from the `insect` row at confidence 0.25 in the [test prompt scores](results/prompt_sweep/stock_prompt_sweep_test.csv). Run the separate [test prompt notebook](02_stock_insect_baseline_wills_test.ipynb) to measure it again. The [validation scores](results/final_insect_training/val/comparison.csv) were written by notebook 03’s **Validation results at the final epoch** cell. Its **Test results for the final models** cell writes the [trained-model test counts](results/final_insect_training/reference_comparison/test_counts.csv). [Experiment notebook](03_deeper_insect_training.ipynb)

At the same 100-epoch budget, adding mosaic found **14 more test insects** and produced **six more false alarms**. We chose the detector to share by **validation recall**, breaking ties by precision and then by the earlier epoch. The mosaic checkpoint at epoch 59 found **198 of 219 validation insects** (90.4% recall). After selection, it found **183 of 208 test insects** (88.0% recall) with 38 false alarms. The table above compares final-epoch checkpoints so the mosaic experiment uses the same training budget in both rows. [Checkpoint selection](results/final_insect_training/candidates.csv) · [Shared model settings](models/trained/model_info.json) · [Shared-model test score](results/final_insect_training/test/comparison.csv)

**About the presentation’s stock bar.** Its 0.04% value averages recall over 13 prompts on **validation**. For the prompt `insect`, stock recall was 0 of 219 on validation. On test, the measured `insect` result was 0 of 208. The test prompt sweep also found zero matches at confidence 0.25 for each of the 13 prompts. At the exploratory 0.01 cutoff, only `animal` found one test insect; the 13-prompt mean there also rounds to 0.04%. That uses a different split and cutoff from the presentation bar. We fixed the reported prompt and cutoff using validation before running the test sweep. The table uses `insect` throughout. [Validation prompt sweep](results/prompt_sweep/stock_prompt_sweep.csv) · [Test prompt sweep](results/prompt_sweep/stock_prompt_sweep_test.csv)

## Where the detector fails

| Missed insect | False alarm |
| --- | --- |
| ![Green caterpillar on a green leaf, with a human label and no predicted box](results/final_insect_training/failures/img1674_best.jpg) | ![Bright hole in a soybean leaf surrounded by a predicted insect box](results/final_insect_training/failures/img703_best.jpg) |
| The shared detector missed a camouflaged caterpillar. | It boxed sunlight through a hole in a leaf. |

Green boxes are human labels and red boxes are predictions. Every validation and test photo contains a labeled insect. We have measured extra boxes on photos with pests, but have not measured how often the detector alerts on a pest-free plant. A next experiment would add insect-free photos of damaged leaves and evaluate on separate pest-free photos. These results come from one dataset and one training seed. [More failure examples](03_failure_analysis.ipynb)

## Run the results

Use Python 3.12 and Git from the repository root. The dataset and detector checkpoints are included. The stock model may download CLIP’s text encoder on first use. Install the project dependencies in the environment you will use for the notebooks.

```sh
python -m pip install -r requirements.txt
```

Open the notebooks in VS Code with the Jupyter extension, or install JupyterLab with `python -m pip install jupyterlab`.

To try the shared epoch-59 detector on one photo, run:

```sh
yolo predict model=models/trained/insect_detector.pt source=data/INSECT12C/val/img1005.jpg imgsz=640 conf=0.25 iou=0.45
```

With the supplied checkpoint, YOLO draws one box and prints the output folder.

- **Check the stock test baseline.** Open the [test prompt notebook](02_stock_insect_baseline_wills_test.ipynb) in the Python environment above and run all cells. It scores William’s 13 prompts, including `insect`, on test at both confidence cutoffs and saves `results/prompt_sweep/stock_prompt_sweep_test.csv`. The original [William notebook](02_stock_insect_baseline_wills_ver.ipynb) keeps his validation analysis and training workflow.
- **Inspect the saved models and results.** Open [notebook 03](03_deeper_insect_training.ipynb) in the **CS117 (Python 3.12)** kernel. Its saved outputs include the nine-model performance table, validation recall by epoch, and train/validation learning curves for each new model. **Restart Kernel and Run All** refreshes these displays with `run_new_training = False` and `recompute_test_scores = False`; it does not start training or inference. The five new experiments each completed 100 epochs. Their best-validation and final epoch-100 weights, histories, and metadata are exported under [models/trained/augmentations](models/trained/augmentations/), which Git includes. New training completions export there automatically. Set `recompute_test_scores = True` only to recheck test inference, or `run_new_training = True` to train missing active configurations.

<details>
<summary>Rerun the training or validation comparison</summary>

In notebook 03, `retrain_originals = True`, `augmentation_recipes = {}`, and `epochs = 100` retrain the original mosaic-on and mosaic-off configurations from stock weights. This replaces the published checkpoints, validation results, and shared detector. Both original runs started before four training-label corrections were committed; retraining on the current annotations may produce different results. The notebook’s five active recipes are no augmentation, mosaic only, shifts/zoom only, HSV only, and horizontal flips only. Set `run_new_training = True` to train missing configurations, while leaving `retrain_originals = False` to preserve the original models. Matching exported runs are reused. `recall_patience = 0` disables early stopping; every new run trains for all 100 epochs and saves its best-validation checkpoint separately. Each original 100-epoch run took about 98 minutes on the project laptop.

To independently recompute the four validation rows from the saved weights, run the imports and settings cells in notebook 03, then add this cell:

```python
from pathlib import Path

trained = settings.trained
checkpoints = [
    ("Stock baseline", 0, settings.stock_weights),
    ("Three epochs", 3, trained / "checkin_epoch_3.pt"),
    ("100 epochs, mosaic off", 100, trained / "plain_epoch_100.pt"),
    ("100 epochs, mosaic on", 100, trained / "mosaic_epoch_100.pt"),
]
output = Path("runs/validation_recheck")
table = evaluation.compare_models(checkpoints, "val", output, settings)
display(table.select("model", "tp", "fp", "fn", "recall", "precision"))
```

The new CSV is saved under `runs/validation_recheck/`. Full epoch-by-epoch plots need the original training logs or exported histories. The supplied figures remain available in `results/final_insect_training/`.

</details>

## Code map and contributions

Ultralytics supplied YOLO-World, its stock weights, trainer, mosaic operation, and validator. The root `predict.py`, `download.py`, and `cog.yaml` came from its [Replicate starter](https://github.com/ultralytics/replicate/tree/0a50b5d7a86c907107461b554728e676086c2e62/yolov8s-worldv2). The INSECT12C authors supplied the original photos and annotations.

| Pipeline stage | Team 12’s work | Files |
| --- | --- | --- |
| Prepare photos and labels | Corrected training annotations, grouped related photos, and configured one class | [Dataset notes](data/INSECT12C/README.md) · [Dataset configuration](insect12c.yaml) |
| Measure the stock model | Scored `insect` and tested alternative prompts | [Validation baseline](02_stock_insect_baseline.ipynb) · [William’s notebook](02_stock_insect_baseline_wills_ver.ipynb) · [Test prompt comparison](02_stock_insect_baseline_wills_test.ipynb) |
| Fine-tune and compare | Set training conditions, saved checkpoints, and compared recall and false alarms | [Experiment notebook](03_deeper_insect_training.ipynb) · [Saved-run loader](scripts/notebook_helpers/reference_runs.py) · [Training helper](scripts/notebook_helpers/training.py) · [Scoring helper](scripts/notebook_helpers/evaluation.py) |
| Inspect errors | Matched predicted boxes to labels and examined misses and false alarms | [Matching script](scripts/error_analysis.py) · [Failure analysis](03_failure_analysis.ipynb) |

[Contributions by team member and presentation roles](CONTRIBUTIONS.md)

**AI assistance.** ChatGPT and Claude helped explain concepts and generate parts of the experiment notebooks. Codex adapted William’s baseline workflow into the separate test-only notebook, revised these instructions, and verified the reported counts against the saved models.

<details>
<summary>Sources and credits</summary>

**INSECT12C.** Everton Castelão Tetila, Fábio Amaral Godoy da Silveira, Anderson Bessa da Costa, Willian Paraguassu Amorim, Gilberto Astolfi, Hemerson Pistori, and Jayme Garcia Arnal Barbedo. “YOLO performance analysis for real-time detection of soybean pests.” *Smart Agricultural Technology* 7 (2024), 100405. The authors provide the data for academic research. Contact them for redistribution permission. [Paper](https://doi.org/10.1016/j.atech.2024.100405) · [Dataset revision](https://github.com/EvertonTetila/INSECT12C-Dataset/tree/ffa37d73b7a0bece6385236b336ab4c36497bc27) · [Authors’ download page](https://evertontetila.ws.ufgd.edu.br/Datasets/)

**YOLO-World.** Tianheng Cheng and colleagues introduced YOLO-World at CVPR 2024. We used Ultralytics’ implementation and AGPL-3.0 stock weights. [Paper](https://arxiv.org/abs/2401.17270) · [Model docs](https://docs.ultralytics.com/models/yolo-world) · [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt) · [License](https://www.ultralytics.com/license)

Ultralytics supplied the bus and soccer smoke-test images and the CLIP fork used to encode prompts. [Sample images](https://github.com/ultralytics/assets/tree/main/im) · [CLIP](https://github.com/ultralytics/CLIP/tree/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40)

</details>
