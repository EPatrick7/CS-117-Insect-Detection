# Finding insects on soybean leaves with YOLO-World

**UC Irvine CS 117 · Fall 2026 · Team 12**

Eric Patrick, Joshua Nunez, William Park, and Xavier Chung

## Summary

We tested whether training improves insect detection on soybean plants.
We trained YOLO-World on INSECT12C and compared five separate augmentations with their combination.
The selected combined model found **183 of 208 test insects (88.0% recall)**; the stock model found none.

## Code map

Run commands from the repository root. Team code is in `src/`. Copied starter code is in `third_party/`.

| Path | Purpose |
| --- | --- |
| [src/reproduce.py](src/reproduce.py) | Build the reported tables and figures. Evaluate the saved checkpoints. |
| [src/quick_run.py](src/quick_run.py) | Train for three epochs with all augmentations and the best saved hyperparameters. |
| [src/train_experiment.py](src/train_experiment.py) | Repeat an individual training experiment with its recorded settings. |
| [src/configs/training/](src/configs/training/) | Record the settings and sources for the eight training recipes. |
| [src/notebooks/01_yolo_world_v2.ipynb](src/notebooks/01_yolo_world_v2.ipynb) | Try the stock detector on ten setup photos. |
| [src/notebooks/02_stock_insect_baseline.ipynb](src/notebooks/02_stock_insect_baseline.ipynb) | Measure the stock baseline and run the original training workflow. |
| [src/notebooks/02_stock_insect_baseline_wills_ver.ipynb](src/notebooks/02_stock_insect_baseline_wills_ver.ipynb) | Compare validation prompts and inspect confusion matrices. |
| [src/notebooks/02_stock_insect_baseline_wills_test.ipynb](src/notebooks/02_stock_insect_baseline_wills_test.ipynb) | Repeat the prompt comparison on the test split. |
| [src/notebooks/03_deeper_insect_training.ipynb](src/notebooks/03_deeper_insect_training.ipynb) | Compare saved models, training histories, and augmentation experiments. |
| [src/notebooks/03_failure_analysis.ipynb](src/notebooks/03_failure_analysis.ipynb) | Inspect missed insects and false alarms. |
| [src/notebooks/04_all_augmentation_grid_search.ipynb](src/notebooks/04_all_augmentation_grid_search.ipynb) | Compare nine weight-decay and momentum settings. |
| [src/notebook_helpers/](src/notebook_helpers/) | Share training, evaluation, plotting, and checkpoint export functions. |
| [src/baseline.py](src/baseline.py) | Run the original stock baseline. |
| [src/finetune.py](src/finetune.py) | Run the original training command. |
| [src/predict.py](src/predict.py) | Save predicted boxes for a folder of photos. |
| [src/error_analysis.py](src/error_analysis.py) | Match boxes and save error counts, crops, and overlays. |
| [src/cross_burst_similarity.py](src/cross_burst_similarity.py) | Compare photos across capture groups. |
| [src/gridsearch_will.py](src/gridsearch_will.py) | Run William's separate training search. |
| [insect12c.yaml](insect12c.yaml) | Define the experiment splits and the single `insect` class. |

[CONTRIBUTIONS.md](CONTRIBUTIONS.md) lists each member's work and presentation roles.

## Borrowed code, models, and data

| Source | Use and changes |
| --- | --- |
| [Ultralytics YOLO-World](https://github.com/ultralytics/ultralytics) | Supplies the model, trainer, validator, and augmentations. We install version 8.4.192. Our code configures and extends this library. |
| [Replicate starter, commit 0a50b5d](https://github.com/ultralytics/replicate/tree/0a50b5d7a86c907107461b554728e676086c2e62/yolov8s-worldv2) | Supplied `predict.py`, `download.py`, and `cog.yaml`. These unchanged files are in [third_party/ultralytics_replicate/](third_party/ultralytics_replicate/). |
| [YOLOv8s-WorldV2 weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt) | Supplies the starting weights in `models/yolov8s-worldv2.pt`. Each training experiment starts from these weights. |
| [YOLO-World paper](https://arxiv.org/abs/2401.17270) | Describes the detector. We did not design its architecture. |
| [Ultralytics CLIP fork, commit 7ffa84b](https://github.com/ultralytics/CLIP/tree/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40) | Encodes the text prompt. The dependency is pinned to this commit. |
| [INSECT12C, revision ffa37d7](https://github.com/EvertonTetila/INSECT12C-Dataset/tree/ffa37d73b7a0bece6385236b336ab4c36497bc27) | Supplies the photos and original labels. We grouped photos, changed the splits, and corrected labels. [Changes](data/INSECT12C/README.md) |
| [INSECT12C paper](https://doi.org/10.1016/j.atech.2024.100405) | Describes the dataset: Tetila and colleagues, *YOLO performance analysis for real-time detection of soybean pests*, 2024. |
| [Ultralytics sample images](https://github.com/ultralytics/assets/tree/main/im) | Supplies the bus and soccer images used in the initial notebook. |

We copied the Replicate starter into a new repository. This repository does not contain the upstream Git history.
Installed libraries stay in the Python environment. [Third-party notes](third_party/README.md) identify the copied files and their license notices.
The [Ultralytics license](https://www.ultralytics.com/license) covers its code and weights.
The dataset authors provide their data for academic research. See their [download page](https://evertontetila.ws.ufgd.edu.br/Datasets/) for terms and contact details.

### AI assistance

ChatGPT substantially generated Eric's notebook code, with human edits as needed.
This applies to `01_yolo_world_v2.ipynb`, `02_stock_insect_baseline.ipynb`, `03_deeper_insect_training.ipynb`, and `04_all_augmentation_grid_search.ipynb` in `src/notebooks/`.

Codex adapted `02_stock_insect_baseline_wills_test.ipynb` from William's notebook.
Codex also generated or substantially revised `src/notebook_helpers/*.py`, `src/quick_run.py`, `src/train_experiment.py`, and `src/reproduce.py`.
Codex moved the files, updated notebook paths, and revised these documents.
Claude substantially generated Joshua's `src/finetune.py`, `src/predict.py`, and `src/error_analysis.py`.
Joshua made human edits to these scripts.
William used Grok for his code in `src/notebooks/02_stock_insect_baseline_wills_ver.ipynb`, `src/cross_burst_similarity.py`, and `src/gridsearch_will.py`.
Earlier assistance also included explanations from ChatGPT and Claude.
The team supplied the project decisions, ran the experiments, and reviewed the results.

## Setup and experiments

### Install

Use **Python 3.12** and Git. Clone the same repository used for the check-in:

```sh
git clone https://github.com/EPatrick7/CS-117-Insect-Detection.git
cd CS-117-Insect-Detection
python -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux, activate it with `source .venv/bin/activate`. In Colab, use the active Python environment.
For an NVIDIA GPU on Windows or Linux, install the CUDA wheels first:

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Install the pinned project dependencies:

```sh
python -m pip install -r requirements.txt
```

The repository includes the dataset, saved checkpoints, and reported outputs. The tracked files total about 1.2 GB before new runs.
The largest individual checkpoint is about 26 MB. No separate checkpoint or dataset download is required.
CLIP can download its text encoder on first use. Keep an internet connection for that download.

### Read the saved results

These commands read the committed measurements. They do not train or run inference:

```sh
python -m src.reproduce tables
python -m src.reproduce figures
```

The outputs go to [results/submission/](results/submission/).
To open the notebooks, run `python -m jupyterlab`. Select the environment installed above.
Notebooks 03 and 04 open saved results by default. Run their cells from top to bottom.
Older exploratory notebooks can start training in their labeled training sections.

### Evaluate the saved models

Recompute the presentation's eight model scores:

```sh
python -m src.reproduce evaluate --group selected --split test
python -m src.reproduce evaluate --group selected --split val
```

Recompute the original fixed-epoch comparison or the later grid search:

```sh
python -m src.reproduce evaluate --group historical --split test
python -m src.reproduce evaluate --group historical --split val
python -m src.reproduce evaluate --group grid --split val
```

Each command uses a GPU when available. Add `--device cpu` to use a CPU.
New scores go to `results/submission/recheck/<group>/<split>/comparison.csv`.
The original measurements remain available for comparison.

### Run the quick training experiment

```sh
python -m src.quick_run --retrain
```

The quick run uses **three epochs, the full training split, all augmentations, and the best saved hyperparameters**.
It uses AdamW, learning rate **0.002**, weight decay **0.001**, and momentum **0.9**.
It also uses batch size **4**, image size **640**, and seed **0**.
The augmentations are mosaic, shifts and zoom, HSV color changes, and horizontal flips.

This short run demonstrates the training, validation, checkpoint selection, and export steps shared by the augmentation experiments and grid search.
It does not reproduce the 100-epoch scores or replace the historical three-epoch check-in model.
Read [summary.json](results/quick_run/epochs_3/summary.json) for its measured runtime and validation results.
Our verification run took **300 seconds (about five minutes)** on an RTX 4070 Laptop GPU.
It found **156 of 219 validation insects (71.23% recall)** and produced **33** false alarms.
`--retrain` trains a new model in separate timestamped folders. Omit it to reuse matching completed runs.
The summary retains each model's recorded execution time and reports the latest invocation time separately.
Use `--dry-run` to print the settings and output paths.
Use `--device cpu` if no GPU is available. CPU training takes longer.

### Repeat full training

Each reported recipe has its own command. New outputs go to separate `reproduction` folders.

```sh
python -m src.train_experiment --experiment checkin
python -m src.train_experiment --experiment no-augmentation
python -m src.train_experiment --experiment mosaic-only
python -m src.train_experiment --experiment shifts-zoom
python -m src.train_experiment --experiment hsv
python -m src.train_experiment --experiment horizontal-flip
python -m src.train_experiment --experiment combined-no-mosaic
python -m src.train_experiment --experiment combined-all
```

The check-in recipe uses three epochs. Each other recipe uses 100 epochs.
For a short run of any individual recipe, add `--epochs 3`.
Add `--dry-run` to inspect the settings. Add `--device cpu` to use a CPU.
The historical recipes use saved label versions from before the corrections. The five separate augmentation recipes use the current labels.
See the [dataset notes](data/INSECT12C/README.md) and [recipe sources](src/configs/training/README.md).
Training can produce different values on different hardware. Evaluate the supplied checkpoints to check the reported counts.
The original 100-epoch runs each took about 98 minutes on the project laptop.

For the nine-trial search, open [notebook 04](src/notebooks/04_all_augmentation_grid_search.ipynb).
Its **Choose the settings** section defines all nine combinations.
Set `run_new_training = True` to train missing combinations. Existing matching exports are reused.
Use a new `experiment_name` to run the full grid again in separate output folders.
To repeat only the winning recipe for 100 epochs, run `python -m src.quick_run --epochs 100`.

To repeat all 13 stock prompts at confidence 0.25 and 0.01, run:

```sh
python -m src.reproduce prompts --split val
python -m src.reproduce prompts --split test
```

Add `--prompt insect` to check only that prompt. Add `--device cpu` to use a CPU.
Outputs go to `results/submission/recheck/prompts/<split>/`. A full sweep writes `stock_prompt_sweep.csv`.
Each prompt also has its own CSV, so a short check does not replace the full sweep.

For the notebook comparison, open [02_stock_insect_baseline_wills_ver.ipynb](src/notebooks/02_stock_insect_baseline_wills_ver.ipynb) or [02_stock_insect_baseline_wills_test.ipynb](src/notebooks/02_stock_insect_baseline_wills_test.ipynb).
Run the imports, **Settings**, **Dataset splits**, **Score**, and **Other prompts** sections in order.
The validation notebook's **Other prompts** section displays saved scores. The test notebook's **Other prompts** section runs inference again.
The validation notebook's later **Fine-tune** section starts a separate training experiment.
For error overlays, run [the failure notebook](src/notebooks/03_failure_analysis.ipynb) from top to bottom.

## Results

### Data and measurement

INSECT12C contains **1,800 photos** and **12 pest categories**. We treat all categories as one class, `insect`.
Related photos stay in the same split. [Split construction and label changes](data/INSECT12C/README.md)

| Split | Photos | Labeled insects | Use |
| --- | ---: | ---: | --- |
| Training | 1,497 | 2,310 | Train the model. |
| Validation | 150 | 219 | Select settings and checkpoints. |
| Test | 140 | 208 | Evaluate selected models. |
| Reserve | 13 | 21 | Set aside ten setup photos and three photos without timestamps. |

All main scores use the prompt **`insect`**, image size **640**, confidence cutoff **0.25**, and NMS IoU **0.45**.
A detection must match one labeled insect at **IoU 0.50 or higher**. Each box and label can match only once.
IoU measures the overlap between two boxes. Recall is the fraction of labeled insects found.
Precision is the fraction of predicted boxes that match insects. A false alarm is an unmatched prediction.

### Presentation: selected checkpoints

Each long run trained for **100 epochs**. We selected its checkpoint using validation recall, then precision, then the earlier epoch.
We used the test split after selection. Our hoped-for **70% recall** was a target, not a measurement.

| Model | Selected epoch | Validation recall | Test found / 208 | Test recall | Test false alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 0.0% | 0 | 0.0% | 0 |
| Three-epoch check-in | 3 | 69.9% | 155 | 74.5% | 35 |
| No augmentation | 5 | 74.4% | 150 | 72.1% | 78 |
| Mosaic only | 24 | 81.3% | 173 | 83.2% | 80 |
| Shifts and zoom only | 41 | 86.3% | 165 | 79.3% | 43 |
| HSV only | 7 | 72.1% | 154 | 74.0% | 74 |
| Horizontal flip only | 22 | 79.5% | 162 | 77.9% | 47 |
| All augmentations | 59 | 90.4% | 183 | 88.0% | 38 |

The selected combined model missed **25** test insects and produced **38** false alarms.
It found **198 of 219** validation insects. Its weights are in [models/trained/insect_detector.pt](models/trained/insect_detector.pt).
The extra combined model without mosaic selected epoch **69**: **172/208 = 82.7%** on test and **84.5%** on validation.
This extra model is in the [full nine-model table](results/final_insect_training/patience_0_comparison/806002bb724e/all_model_performance.csv).

![Test recall for the eight models shown in the presentation](results/submission/figures/presentation_test_recall.png)

### Other reported measurements

| Comparison | Recorded result | Context |
| --- | --- | --- |
| Check-in stock baseline | **0/219**, or **0%** recall | 150 validation photos; confidence 0.25. |
| Check-in trained model | **153 found, 66 missed, 38 false alarms**; **69.86% recall**, **80.1% precision**, **mAP50 0.67** | Three epochs; validation; confidence 0.25. |
| Stock reference in the validation curve | **0.04% recall** | Mean of 13 validation prompts at confidence 0.25. The presentation's test bar is 0.0%. |
| Historical low-confidence check-in claim | **1.37% recall** | The submission check found **3/219 = 1.37%** at confidence 0.01. An older saved `insect` sweep records **2/219 = 0.91%**. |
| Epoch 100, mosaic off | Validation **175/219 = 79.9%**, **32** false alarms; test **168/208 = 80.8%**, **20** false alarms | Final-epoch checkpoint, separate from the selected-epoch table. |
| Epoch 100, mosaic on | Validation **190/219 = 86.8%**, **46** false alarms; test **182/208 = 87.5%**, **26** false alarms | Mosaic added **14** test finds and **6** false alarms at the same training budget. |
| Later grid-search winner | Validation **201/219 = 91.78%**, **47** false alarms, **81.05% precision**, epoch **78** | AdamW; learning rate 0.002; weight decay 0.001; momentum 0.9. Selected from nine 100-epoch runs. |
| Failure-notebook comparison | **49** newly found insects; **4** newly missed insects | Separate box matcher on validation. It counts **154** and **199** finds; the main validator counts **153** and **198**. |

The grid search is a later experiment. It does not change the detector reported in the presentation.
[Measurement notes](results/submission/measurement_notes.md) distinguish the procedures and counting methods.

### Results linked to code

Run these commands from the repository root. Table generation reads saved measurements; evaluation commands run the detector again.

| Reported result | Produced by | Saved output |
| --- | --- | --- |
| Dataset sizes and label counts | `python -m src.reproduce tables` | [dataset_counts.csv](results/submission/dataset_counts.csv) |
| Presentation's eight test results | `python -m src.reproduce evaluate --group selected --split test` | [Reported table](results/submission/presentation_test.csv); new runs: `results/submission/recheck/selected/test/comparison.csv` |
| Selected validation results | `python -m src.reproduce evaluate --group selected --split val` | [Reported table](results/submission/presentation_validation.csv); new runs: `results/submission/recheck/selected/val/comparison.csv` |
| Test bars and validation curves | `python -m src.reproduce figures` | [Test bars](results/submission/figures/presentation_test_recall.png); [validation curves](results/submission/figures/experiment_validation_curves.png) |
| Check-in baseline, precision, recall, and mAP50 | `python -m src.reproduce evaluate --group historical --split val` | [checkin.csv](results/submission/checkin.csv); [original measurements](results/final_insect_training/val/comparison.csv) |
| Original fixed-epoch comparison | `python -m src.reproduce evaluate --group historical --split test` | [historical_fixed_epoch.csv](results/submission/historical_fixed_epoch.csv) |
| Stock prompts and low-confidence results | `python -m src.reproduce prompts --split val` and `--split test`; notebook **Score** and **Other prompts** sections listed above | [prompt_summary.csv](results/submission/prompt_summary.csv); [raw results](results/prompt_sweep/); new sweeps: `results/submission/recheck/prompts/<split>/stock_prompt_sweep.csv` |
| Nine-trial search and winning hyperparameters | Notebook 04: **Load or train the models**, **Compare the models**, **See how learning changed over time**; `python -m src.reproduce evaluate --group grid --split val` | [grid_search.csv](results/submission/grid_search.csv); [winner](results/submission/grid_winner.json); [curves](results/all_augmentation_grid_search/) |
| Three-epoch quick run | `python -m src.quick_run --retrain` | [summary.json](results/quick_run/epochs_3/summary.json); [history](results/quick_run/epochs_3/training_history.csv) |
| Presentation failure examples | Failure notebook: **Light Mistaken**, **Camouflaged**, **Leaf Damage and Discoloration**. `python -m src.reproduce figures` exports the recorded images. | [Caterpillar](results/submission/figures/img1674_best.jpg); [bright hole](results/submission/figures/img703_best.jpg); [leaf damage](results/submission/figures/img1208_best.jpg) |
| 49 newly found and 4 newly missed insects | Failure notebook: **Best Model Vs. 3 Epoch** | [Notebook outputs](src/notebooks/03_failure_analysis.ipynb) |
| All listed numeric claims | `python -m src.reproduce tables` | [reported_claims.csv](results/submission/reported_claims.csv) |

### Failure cases and limits

The detector can miss a green caterpillar on a green leaf. It can treat a bright hole or leaf damage as an insect.
Green boxes show human labels. Red boxes show predictions.

| Missed caterpillar | False alarm on a bright hole | False alarm on leaf damage |
| --- | --- | --- |
| ![Missed caterpillar](results/submission/figures/img1674_best.jpg) | ![Bright hole](results/submission/figures/img703_best.jpg) | ![Leaf damage](results/submission/figures/img1208_best.jpg) |

Every validation and test photo contains a labeled insect. We measured false boxes on these photos, but not alerts on pest-free plants.
The experiments use one dataset and one training seed. A useful next test would include pest-free photos of damaged leaves.
