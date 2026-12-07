# Team 12 contributions

We used [Ultralytics' YOLO-World implementation](https://github.com/ultralytics/ultralytics), its pretrained weights, and its [Replicate starter](third_party/README.md). The three copied starter files are in [third_party/ultralytics_replicate](third_party/ultralytics_replicate/). The original photos and pest labels came from [INSECT12C](https://github.com/EvertonTetila/INSECT12C-Dataset). Our work covers the data splits, training experiments, evaluation, and error analysis.

See the [README](README.md#ai-assistance) for AI tool and file credits.

## Joshua Nunez

- Developed and edited the fine-tuning script. [Training script](src/finetune.py)
- Set up the initial training, validation, and test lists.
- Tested and debugged training in Google Colab.
- Developed and edited the folder prediction script. [Prediction script](src/predict.py)
- Developed and edited the box-matching tool. It saves crops of missed insects and false alarms. [Error analysis script](src/error_analysis.py)
- Examined stock-model false alarms. Some predicted boxes covered whole leaves, or about 77% of the photo.
- Presentation: slide 3, What We Did.

## Eric Patrick

- Set up the repository from the Ultralytics starter.
- Developed the smoke-test notebook for ten soybean photos. [Smoke test](src/notebooks/01_yolo_world_v2.ipynb)
- Added the INSECT12C photos and original labels. [Dataset](data/INSECT12C/)
- Ran an early three-epoch trial with Joshua's training script.
- Combined Xavier's baseline with the three-epoch results in the check-in notebook. [Check-in notebook](src/notebooks/02_stock_insect_baseline.ipynb)
- Checked related photos, built the grouped split, and trained the reported three-epoch model on that split. [Split details](data/INSECT12C/README.md)
- Ran two 100-epoch experiments from the same stock weights, with mosaic on and off. [Training notebook](src/notebooks/03_deeper_insect_training.ipynb)
- Scored the four original models on the same 150 validation photos. Plotted precision and recall at different confidence cutoffs. [Validation scores](results/final_insect_training/val/comparison.csv) · [Precision-recall curve](results/final_insect_training/val/precision_recall.png)
- Selected and exported the epoch-59 mosaic model using validation recall. [Model settings](models/trained/model_info.json)
- Added pictures showing William's label updates for four training photos. [Label comparisons](results/label_comparison_4630e48a/)
- Ran five more 100-epoch experiments: no augmentation, mosaic only, shifts and zoom only, HSV only, and horizontal flips only. Saved their checkpoints, histories, and comparisons. [Exported models](models/trained/augmentations/)
- Added and ran the notebook grid search, first with nine optimizer settings and then extended to 18. Saved its ranking and the model selected by validation recall. [Notebook](src/notebooks/04_all_augmentation_grid_search.ipynb) · [Results](results/all_augmentation_grid_search/leaderboard.csv)
- Scored each grid run's validation-selected checkpoint on the test split. This produced the video's 188/208 (90.4%) result. [Test counts](results/all_augmentation_grid_search/test/test_counts.csv)
- Adapted William's prompt workflow into a separate test notebook. [Test prompt notebook](src/notebooks/02_stock_insect_baseline_wills_test.ipynb)
- Organized the submission files, added the quick training command, and revised the run instructions and source credits. [Quick training command](src/quick_run.py) · [Run instructions](README.md)
- Presentation: slide 1, Question; slides 4-5, The Result.
- Highlight video: wrote and recorded the voiceover and made manual edits. ChatGPT did most of the editing (see the [README](README.md#ai-assistance)).

## William Park

- Extended Eric's check-in notebook in a separate file. [William's notebook](src/notebooks/02_stock_insect_baseline_wills_ver.ipynb)
- Added confusion matrices showing found insects, missed insects, and false alarms.
- Tested 16 stock-model prompts at confidence cutoffs of 0.25 and 0.01. [Prompt scores](results/prompt_sweep/stock_prompt_sweep.csv)
- Added tables and plots comparing 13 of those prompts.
- Compared the YOLO and XML annotations and updated labels for four training photos. [Label changes](data/INSECT12C/README.md#label-corrections)
- Added a script to check visual matches between capture groups and saved its match report. [Matching script](src/cross_burst_similarity.py) · [Report](results/cross_burst_matches.csv)
- Added a command-line grid search for training settings. [Grid-search script](src/gridsearch_will.py)
- Presentation: slide 2, Data & Baseline.

## Xavier Chung

- Wrote the original baseline script for the stock detector with the prompt `insect`. [Baseline script](src/baseline.py)
- Built the failure-analysis notebook with Joshua's box-matching tool. Compared the three-epoch model and Eric's epoch-59 model on the same 150 validation photos. [Failure analysis](src/notebooks/03_failure_analysis.ipynb)
- Showed that both models missed a camouflaged caterpillar and mistook leaf holes or damage for insects.
- Compared which insects changed between models. The saved comparison records 48 insects found by the epoch-59 model that the three-epoch model missed, and three insects missed by the epoch-59 model that the three-epoch model found. [Comparison data](results/failure_analysis/comparison.json)
- Added captions and side-by-side photos of improvements, including a bug in shadow and a beetle at a leaf edge.
- Presentation: slide 6, Where It Fails.
