# Finding insects on soybean leaves with YOLO-World

**UC Irvine CS 117 · Fall 2026 · Team 12**

Eric Patrick, Joshua Nunez, William Park, and Xavier Chung

## Summary

We tested whether training improves insect detection on soybean plants.
We trained YOLO-World on INSECT12C and compared individual augmentation settings with their combination.
The original combined model found **183 of 208 test insects (88.0% recall)**, and a later 18-run grid search reached **188 of 208 (90.4% best observed test recall)**; the stock model found none. [Selection details](#highlight-video-results)

## Code map

Run commands from the repository root. Team code is in `src/`. Copied starter code is in `third_party/`.

| Path | Purpose |
| --- | --- |
| [src/notebooks/03_deeper_insect_training.ipynb](src/notebooks/03_deeper_insect_training.ipynb) | Start here: compare saved models, training histories, and augmentation experiments. |
| [src/notebooks/04_all_augmentation_grid_search.ipynb](src/notebooks/04_all_augmentation_grid_search.ipynb) | Follow the later 18-run optimizer search and its validation and test results. |
| [src/notebooks/03_failure_analysis.ipynb](src/notebooks/03_failure_analysis.ipynb) | Inspect missed insects and false alarms. |
| [src/notebooks/01_yolo_world_v2.ipynb](src/notebooks/01_yolo_world_v2.ipynb) | Try the stock detector on ten setup photos. |
| [src/notebooks/02_stock_insect_baseline.ipynb](src/notebooks/02_stock_insect_baseline.ipynb) | Measure the stock baseline and run the original training workflow. |
| [src/notebooks/02_stock_insect_baseline_wills_ver.ipynb](src/notebooks/02_stock_insect_baseline_wills_ver.ipynb) | Compare validation prompts and inspect confusion matrices. |
| [src/notebooks/02_stock_insect_baseline_wills_test.ipynb](src/notebooks/02_stock_insect_baseline_wills_test.ipynb) | Repeat the prompt comparison on the test split. |
| [src/notebook_helpers/](src/notebook_helpers/) | Share training, evaluation, plotting, and checkpoint export functions. |
| [src/reproduce.py](src/reproduce.py) | Build the reported tables and figures. Evaluate the saved checkpoints. |
| [src/quick_run.py](src/quick_run.py) | Train a short or full run of the validation-winning or 90.4% test-recall recipe. |
| [src/train_experiment.py](src/train_experiment.py) | Repeat an individual training experiment with its recorded settings and label version. |
| [src/configs/training/](src/configs/training/) | Record the settings and sources for the eight training recipes. |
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
| [YOLO-World paper](https://arxiv.org/abs/2401.17270) | Describes the detector architecture used in our experiments. |
| [Ultralytics CLIP fork, commit 7ffa84b](https://github.com/ultralytics/CLIP/tree/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40) | Encodes the text prompt. The dependency is pinned to this commit. |
| [INSECT12C, revision ffa37d7](https://github.com/EvertonTetila/INSECT12C-Dataset/tree/ffa37d73b7a0bece6385236b336ab4c36497bc27) | Supplies the photos and original labels. We grouped photos, changed the splits, and corrected labels. [Changes](data/INSECT12C/README.md) |
| [INSECT12C paper](https://doi.org/10.1016/j.atech.2024.100405) | Describes the dataset: Tetila and colleagues, *YOLO performance analysis for real-time detection of soybean pests*, 2024. |
| [Ultralytics sample images](https://github.com/ultralytics/assets/tree/main/im) | Supplies the bus and soccer images used in the initial notebook. |

The project started from the Replicate example linked above. [Third-party notes](third_party/README.md) list the copied files and their license notices.
Installed libraries are listed in [requirements.txt](requirements.txt).
The [Ultralytics license](https://www.ultralytics.com/license) covers its code and weights.
The dataset authors provide their data for academic research. See their [download page](https://evertontetila.ws.ufgd.edu.br/Datasets/) for terms and contact details.

### AI assistance

We used ChatGPT, Claude, Grok, and Codex to generate and revise code and explain concepts, with human edits as needed.
The team selected and ran the experiments and reviewed the results.

The tools were used in these files:

- **ChatGPT:** `01_yolo_world_v2.ipynb`, `02_stock_insect_baseline.ipynb`, `03_deeper_insect_training.ipynb`, and `04_all_augmentation_grid_search.ipynb` in `src/notebooks/`.
- **Claude:** `src/finetune.py`, `src/predict.py`, and `src/error_analysis.py`. Also added the grid-search test claims to `src/reproduce.py` and the README's highlight-video section.
- **Grok:** `src/notebooks/02_stock_insect_baseline_wills_ver.ipynb`, `src/cross_burst_similarity.py`, and `src/gridsearch_will.py`.
- **Codex:** `src/notebook_helpers/*.py`, `src/quick_run.py`, `src/train_experiment.py`, `src/reproduce.py`, and the adaptation of `src/notebooks/02_stock_insect_baseline_wills_test.ipynb`. Also used for result exports in `src/notebooks/03_failure_analysis.ipynb`, notebook 04's saved-results controls and portable paths, folder organization, and documentation.
- **Highlight video:** ChatGPT edited the video in Shotcut, including the animations, charts, and on-screen graphics. Eric Patrick wrote and recorded the voiceover and made manual edits to the video. Background music: *Bugs VS Bunnies* menu theme by P1 Games (Apache 2.0).

## Setup and experiments

### Install

Python 3.12. The dataset, checkpoints, and saved results are all in the repository, so there is nothing else to download.

```sh
git clone https://github.com/EPatrick7/CS-117-Insect-Detection.git
cd CS-117-Insect-Detection
python -m pip install -r requirements.txt
```

For an NVIDIA GPU, first run `python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121`. Everything also runs on a CPU, just more slowly.

### Run the notebooks

Start `python -m jupyterlab` from the repository root and run each notebook top to bottom (**Run → Run All Cells**).
By default they load the saved checkpoints and results, so nothing retrains. Each took under 30 seconds on an RTX 4070 Laptop GPU.

| Notebook | Reproduces |
| --- | --- |
| [03_deeper_insect_training.ipynb](src/notebooks/03_deeper_insect_training.ipynb) | The presentation's models: stock baseline, augmentation experiments, learning curves, and the fixed-epoch comparison. |
| [04_all_augmentation_grid_search.ipynb](src/notebooks/04_all_augmentation_grid_search.ipynb) | The 18-run grid search: its validation ranking and each run's test score, including the video's 90.4%. |
| [03_failure_analysis.ipynb](src/notebooks/03_failure_analysis.ipynb) | The failure examples and the 48 newly found / 3 newly missed comparison. Reruns both models on the validation photos. |
| [02_stock_insect_baseline_wills_test.ipynb](src/notebooks/02_stock_insect_baseline_wills_test.ipynb) | The 13 stock prompts on the test split. |

To retrain in notebook 04, set `run_new_training = True` and use a new `experiment_name`; set `recompute_test_scores = True` to rerun test inference.
Notebooks 01 and 02 are earlier exploratory work behind the check-in baseline.

### Command-line alternatives

`tables` and `figures` only read saved measurements. `evaluate` and `prompts` rerun the detector and write to `results/submission/recheck/`, leaving the originals unchanged. Each also accepts `--split val`.

```sh
python -m src.reproduce tables                                    # every table in results/submission/
python -m src.reproduce figures                                   # the README figures
python -m src.reproduce evaluate --group selected --split test    # presentation models
python -m src.reproduce evaluate --group historical --split test  # fixed-epoch comparison
python -m src.reproduce evaluate --group grid --split test        # 18 grid-search models
python -m src.reproduce prompts --split test                      # 13 stock prompts
```

### Training

A full 100-epoch run takes about 98 minutes on an RTX 4070 Laptop GPU, so `quick_run` trains a 3-epoch version (about 5 minutes; 156/219 = 71.2% validation recall, saved in [summary.json](results/quick_run/epochs_3/summary.json)).

```sh
python -m src.quick_run --retrain                          # 3 epochs, validation-winning grid recipe
python -m src.quick_run --recipe test-best --retrain       # 3 epochs, the video's 90.4% recipe
python -m src.train_experiment --experiment combined-all   # one presentation recipe, 100 epochs
```

Add `--epochs 100` to `quick_run` for a full run, or `--epochs 3` to `train_experiment` for a short one.
The other `train_experiment` recipes are `checkin`, `no-augmentation`, `mosaic-only`, `shifts-zoom`, `hsv`, `horizontal-flip`, and `combined-no-mosaic` ([sources](src/configs/training/README.md)).
Retraining on other hardware gives slightly different numbers; evaluate the supplied checkpoints to check the reported counts.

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

### Selected checkpoints and later tuning

The first eight rows are the presentation's models; the final row adds the later tuned model.
Each long run trained for **100 epochs**, with its checkpoint selected using validation recall, then precision, then the earlier epoch.
The tuned configuration had the highest observed test recall among the 18 grid runs. The project target was **70% recall**.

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
| Tuned grid model | 78 | 90.0% | 188 | **90.4%** | 47 |

The original combined model missed **25** test insects and produced **38** false alarms.
It found **198 of 219** validation insects. Its weights are in [models/trained/insect_detector.pt](models/trained/insect_detector.pt).
The tuned grid model is explained under [Highlight video results](#highlight-video-results).
The extra combined model without mosaic selected epoch **69**: **172/208 = 82.7%** on test and **84.5%** on validation.
This extra model is in the [original nine-model augmentation table](results/final_insect_training/patience_0_comparison/806002bb724e/all_model_performance.csv).

![Test recall for the eight presentation models and the later tuned grid model](results/submission/figures/presentation_test_recall.png)

### Other reported measurements

| Comparison | Recorded result | Context |
| --- | --- | --- |
| Check-in stock baseline | **0/219**, or **0%** recall | 150 validation photos; confidence 0.25. |
| Check-in trained model | **153 found, 66 missed, 38 false alarms**; **69.86% recall**, **80.1% precision**, **mAP50 0.67** | Three epochs; validation; confidence 0.25. |
| Stock reference in the validation curve | **0.04% recall** | Mean of 13 validation prompts at confidence 0.25. The presentation's test bar is 0.0%. |
| Stock baseline at low confidence | **3/219 = 1.37% recall** | Validation; confidence 0.01. [Run comparison](results/submission/measurement_notes.md) |
| Epoch 100, mosaic off | Validation **175/219 = 79.9%**, **32** false alarms; test **168/208 = 80.8%**, **20** false alarms | Final-epoch checkpoint, separate from the selected-epoch table. |
| Epoch 100, mosaic on | Validation **190/219 = 86.8%**, **46** false alarms; test **182/208 = 87.5%**, **26** false alarms | Mosaic added **14** test finds and **6** false alarms at the same training budget. |
| Later grid-search winner | Validation **201/219 = 91.78%**, **47** false alarms, **81.05% precision**, epoch **78** | AdamW; learning rate 0.002; weight decay 0.001; momentum 0.9. Selected from 18 100-epoch runs. Test: **181/208 = 87.0%**, **41** false alarms. |
| Failure-notebook comparison | **48** newly found insects; **3** newly missed insects | Validation; compares the check-in and epoch-59 models. [Comparison data](results/failure_analysis/comparison.json) |

The presentation reports the epoch-59 combined model. The later grid search reports its selected model separately.
[Measurement notes](results/submission/measurement_notes.md) describe the procedures, run comparisons, and counting methods.

### Highlight video results

The video was made after the presentation and reports the later grid search, not the epoch-59 presentation model.
Its result is **188/208 = 90.4% test recall**: 20 missed insects, 47 false alarms, 80.0% precision.

- Model: learning rate 0.002, weight decay 0.0001, momentum 0.9, all augmentations. [Checkpoint](models/trained/all_augmentation_grid_search/augmentations/lr-0-002-wd-0-0001-momentum-0-9-d0ba1fae4ab4/best_val_recall.pt), epoch 78, chosen by that run's validation recall (197/219 = 90.0%).
- Notebook 04's **Test every validation-selected model** section scored each of the 18 runs on the test split. This run had the highest test recall. It tied with weight decay 0.0005 (188/208, 66 false alarms), and the video uses the run with fewer false alarms.
- **Selection:** 90.4% is the highest observed recall after comparing test scores, rather than an independent estimate of the chosen configuration's performance. The run ranked first on validation scored **181/208 = 87.0%** on test.
- The video's example detections and failure images come from the epoch-59 presentation model.

| Number in the video | Source |
| --- | --- |
| About 1,800 photos; 1,497 / 150 / 140 photo splits | [Data and measurement](#data-and-measurement) |
| Stock model: 0/208 test insects; 13 prompts tried | [Selected checkpoints](#selected-checkpoints-and-later-tuning); [prompt summary](results/submission/prompt_summary.csv) |
| Fine-tuned: 188/208 = 90.4% test recall | [grid test counts](results/all_augmentation_grid_search/test/test_counts.csv) |
| Missed caterpillar, bright-hole and overlapping-leaf false alarms | [Failure cases](#failure-cases-and-limits) |

### Results linked to code

Notebook entries name the section to read after running that notebook top to bottom. Commands run from the repository root.

| Reported result | Produced by | Saved output |
| --- | --- | --- |
| Dataset sizes and label counts | `python -m src.reproduce tables` | [dataset_counts.csv](results/submission/dataset_counts.csv) |
| Presentation's eight test results | Notebook 03: **Performance of all selected models**; `python -m src.reproduce evaluate --group selected --split test` | [Reported table](results/submission/presentation_test.csv); new runs: `results/submission/recheck/selected/test/comparison.csv` |
| Selected validation results | Notebook 03: **Performance of all selected models**; `python -m src.reproduce evaluate --group selected --split val` | [Reported table](results/submission/presentation_validation.csv); new runs: `results/submission/recheck/selected/val/comparison.csv` |
| Nine-model README comparison and validation curves | `python -m src.reproduce figures`, using the notebook 03 and 04 measurements | [Nine-model table](results/submission/readme_test.csv); [test bars](results/submission/figures/presentation_test_recall.png); [validation curves](results/submission/figures/experiment_validation_curves.png) |
| Check-in baseline, precision, recall, and mAP50 | `python -m src.reproduce evaluate --group historical --split val` | [checkin.csv](results/submission/checkin.csv); [original measurements](results/final_insect_training/val/comparison.csv) |
| Original fixed-epoch comparison | Notebook 03: **What the historical fixed-budget results show**; `python -m src.reproduce evaluate --group historical --split test` | [historical_fixed_epoch.csv](results/submission/historical_fixed_epoch.csv) |
| Stock prompts and low-confidence results | `02_stock_insect_baseline_wills_test.ipynb`: **Score**, **Other prompts**; `python -m src.reproduce prompts --split test` (or `--split val`) | [prompt_summary.csv](results/submission/prompt_summary.csv); [raw results](results/prompt_sweep/); new sweeps: `results/submission/recheck/prompts/<split>/stock_prompt_sweep.csv` |
| 18-trial search and winning hyperparameters | Notebook 04: **Load or train the models**, **Compare the models**, **See how learning changed over time**; `python -m src.reproduce evaluate --group grid --split val` | [grid_search.csv](results/submission/grid_search.csv); [winner](results/submission/grid_winner.json); [curves](results/all_augmentation_grid_search/) |
| Video: 188/208 = 90.4% test recall; grid winner 181/208 = 87.0% | Notebook 04: **Test every validation-selected model**; `python -m src.reproduce evaluate --group grid --split test` | [test_counts.csv](results/all_augmentation_grid_search/test/test_counts.csv); [grid_test.csv](results/submission/grid_test.csv); [test chart](results/all_augmentation_grid_search/test/selected_test_scores.png); new runs: `results/submission/recheck/grid/test/comparison.csv` |
| Three-epoch quick run | `python -m src.quick_run --retrain` | [summary.json](results/quick_run/epochs_3/summary.json); [history](results/quick_run/epochs_3/training_history.csv) |
| Presentation failure examples | Failure notebook: **Light Mistaken**, **Camouflaged**, **Leaf Damage and Discoloration**. `python -m src.reproduce figures` exports the recorded images. | [Caterpillar](results/submission/figures/img1674_best.jpg); [bright hole](results/submission/figures/img703_best.jpg); [leaf damage](results/submission/figures/img1208_best.jpg) |
| 48 newly found and 3 newly missed insects | Failure notebook: **Best Model Vs. 3 Epoch** | [Comparison](results/failure_analysis/comparison.json); [check-in errors](results/failure_analysis/checkin_errors.csv); [epoch-59 errors](results/failure_analysis/best_errors.csv) |
| All reported measurements and targets | `python -m src.reproduce tables` | [reported_claims.csv](results/submission/reported_claims.csv) |

### Failure cases and limits

The detector can miss a green caterpillar on a green leaf. It can treat a bright hole or leaf damage as an insect.
Green boxes show human labels. Red boxes show predictions.

| Missed caterpillar | False alarm on a bright hole | False alarm on leaf damage |
| --- | --- | --- |
| ![Missed caterpillar](results/submission/figures/img1674_best.jpg) | ![Bright hole](results/submission/figures/img703_best.jpg) | ![Leaf damage](results/submission/figures/img1208_best.jpg) |

The evaluation covers photos that contain insects from one dataset, with one training seed.
False alarms are unmatched boxes on these photos. Testing on pest-free plants and additional seeds is future work.
