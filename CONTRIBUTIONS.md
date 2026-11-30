# Team 12 contributions

We started with [Ultralytics’ YOLO-World implementation](https://github.com/ultralytics/ultralytics), its pretrained weights, and the [Replicate starter](https://github.com/ultralytics/replicate/tree/0a50b5d7a86c907107461b554728e676086c2e62/yolov8s-worldv2). The starter supplied the root `predict.py`, `download.py`, and `cog.yaml`. The soybean photos and original pest annotations came from [INSECT12C](https://github.com/EvertonTetila/INSECT12C-Dataset). Our work covers the data splits, training experiments, evaluation, and error analysis.

## Joshua Nunez

- Wrote the fine-tuning script that runs Ultralytics’ trainer on the soybean dataset. [Training script](scripts/finetune.py)
- Set up the original training, validation, and test lists using the dataset’s archive folders. [Original split code](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/ae8186d)
- Tested and debugged the training workflow in Google Colab. [Contribution notes](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/142902f)
- Wrote a script that runs a detector on a folder of photos and saves its predicted boxes for each photo. [Prediction script](scripts/predict.py)
- Wrote the tool that matches predicted boxes to hand-labeled insects. It saves crops of missed insects and false alarms so the team can inspect them. [Error analysis script](scripts/error_analysis.py)
- Examined the stock detector’s false alarms and found it sometimes boxed whole leaves. The incorrect boxes covered about 77% of the photo. [Recorded finding](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/142902f)

## Eric Patrick

- Set up the team repository from Ultralytics’ YOLO-World starter. [Initial commit](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/0d02f21)
- Wrote the smoke-test notebook to try the pretrained model on ten soybean photos and see which insects it picked up. [Smoke-test notebook](01_yolo_world_v2.ipynb)
- Added the INSECT12C photos and their original annotations to the repository. [Dataset import](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/2158a5b)
- Ran the first three-epoch fine-tuning experiment using Joshua’s training setup. [Check-in experiment](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/c6d9d06)
- Put Xavier’s baseline and the three-epoch results into the team’s check-in notebook so readers could compare both models on the same photos. [Check-in notebook](02_stock_insect_baseline.ipynb)
- Caught a problem with the original split. Two photos of the same beetle, taken one second apart, had landed in training and test. [Dataset notes](data/INSECT12C/README.md)
- Rebuilt the training, validation, and test folders to keep repeat shots together. [Split revision](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/95b40e7)
- Ran two 100-epoch experiments from the same pretrained weights, one with mosaic augmentation and one without, to measure its effect. [Training notebook](03_deeper_insect_training.ipynb)
- Scored all four models on the same 150 validation photos and saved the comparison table. [Validation scores](results/final_insect_training/val/comparison.csv)
- Plotted how precision and recall changed as the confidence cutoff moved. [Precision–recall curve](results/final_insect_training/val/precision_recall.png)
- Selected and exported the epoch-59 mosaic model, which had the highest validation recall. [Saved model and settings](models/trained/)
- Added before-and-after pictures showing William’s four training-label corrections. [Label comparisons](results/label_comparison_4630e48a/)

## William Park

- Forked Eric’s check-in notebook and extended it in a separate file. [William’s notebook](02_stock_insect_baseline_wills_ver.ipynb) · [First version](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/da69f1c)
- Added confusion matrices to his fork so readers could see how many insects each model found, how many it missed, and how many false alarms it raised. [Confusion matrices](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/da69f1c)
- Tested 16 text prompts with the stock detector at confidence cutoffs of 0.25 and 0.01. [All prompt scores](results/prompt_sweep/stock_prompt_sweep.csv)
- Added tables and plots to his fork comparing 13 of those prompts. [Prompt comparison](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/3cf79dd)
- Fixed mismatched bounding boxes in four training photos by checking the YOLO labels against the XML annotations. [Four label corrections](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/4630e48)

## Xavier Chung

- Wrote the team’s original baseline script to measure how well pretrained YOLO-World detected soybean pests with the prompt `insect`. [Baseline script](scripts/baseline.py) · [Original commit](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/4906473)
- Built the failure-analysis notebook around Joshua’s box-matching tool. He used it to compare the three-epoch model and Eric’s selected epoch-59 model on the same 150 validation photos. [Failure analysis](03_failure_analysis.ipynb)
- Showed how both models missed a camouflaged caterpillar and mistook holes or damaged spots on leaves for insects. [Labeled examples](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/923b55b)
- Counted which individual insects changed between models. His analysis found that the epoch-59 model picked up 49 insects the three-epoch model missed and missed four the three-epoch model had found. [Model comparison](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/44d75a3)
- Added captioned, side-by-side photos showing where the newer model improved, including a bug in shadow and a beetle at the edge of a leaf. [Captioned comparisons](https://github.com/EPatrick7/CS-117-Insect-Detection/commit/a8050ab)

## Presentation
Slide 0: Title (All)
Slide 1: Question: Eric
Slide 2: Data & Baseline: William
Slide 3: What We Did: Josh
Slide 4-5: The Result: Eric
Slide 6: Where It Fails: Xavier