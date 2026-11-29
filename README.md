# Finding insects on soybean leaves with YOLO-World

**UC Irvine CS 117 · Fall 2026 · Team 12**

Eric Patrick, Joshua Nunez, William Park, and Xavier Chung

How many insects does YOLO-World find on soybean leaves, and how much does training on soybean photos help?

## Results

We tested four models on the same 150 validation photos. They contain 219 labeled insects. We used the prompt `insect`, a confidence cutoff of **0.25**, and a box overlap (IoU) of at least **0.50** to count a match.

| Model | Insects found | False alarms | Recall | Precision | mAP@50¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock YOLOv8s-WorldV2 | 0 | 0 | 0.0% | — | 0.00 |
| Three-epoch check-in | 153 | 38 | 69.9% | 80.1% | 0.67 |
| 100 epochs, mosaic off | 175 | 32 | 79.9% | 84.5% | 0.78 |
| 100 epochs, mosaic on | 190 | 46 | 86.8% | 80.5% | 0.85 |

¹ mAP uses the same 0.25 cutoff as the check-in. Stock precision is blank because the model drew no boxes.

Mosaic combines four training photos into one. After 100 epochs, mosaic found **15 more insects** and raised **14 more false alarms** than training with mosaic off. We kept the model from epoch 59 because it had the highest validation recall. It found **198 of 219 insects** (90.4% recall, 82.2% precision). [Scores](results/final_insect_training/val/comparison.csv) · [Precision–recall curve](results/final_insect_training/val/precision_recall.png) · [Saved model settings](models/trained/model_info.json)

We also tried 16 prompts with the stock model. At the same cutoff, `bug`, `beetle`, and `caterpillar` each found zero insects. The best any prompt did was one. [Prompt results](results/prompt_sweep/stock_prompt_sweep.csv)

## Data

INSECT12C has 1,800 soybean photos. We took 10 out for the smoke test. Three more had no timestamp and were also excluded to be careful. The rest went into training (1,497), validation (150), and test (140). We kept repeat shots together and counted all 12 pest categories as “insect.” [Dataset notes](data/INSECT12C/README.md)

## What we built

Ultralytics supplied the model, pretrained weights, trainer, and mosaic augmentation. The root `predict.py`, `download.py`, and `cog.yaml` came from its [Replicate starter](https://github.com/ultralytics/replicate/tree/0a50b5d7a86c907107461b554728e676086c2e62/yolov8s-worldv2).

| Our work | Files |
| --- | --- |
| Split the photos and checked the labels | [Dataset notes](data/INSECT12C/README.md) · [Training config](insect12c.yaml) |
| Measured the stock baseline and trained the first model | [Check-in notebook](02_stock_insect_baseline.ipynb) · [Training script](scripts/finetune.py) |
| Ran both 100-epoch experiments and scored the models | [Final experiment](03_deeper_insect_training.ipynb) |
| Matched predicted boxes to labels and inspected mistakes | [Matching script](scripts/error_analysis.py) · [Failure examples](03_failure_analysis.ipynb) |

[Who did what](CONTRIBUTIONS.md)

## Where it fails

| Missed insect | False alarm |
| --- | --- |
| ![A labeled green caterpillar blends into a green leaf and has no prediction box](results/final_insect_training/failures/img1674_best.jpg) | ![A red prediction box surrounds a bright hole in a leaf](results/final_insect_training/failures/img703_best.jpg) |
| The model missed the green caterpillar on the lower leaf. | The model marked a hole in the leaf as an insect. |

Green boxes are human labels. Red boxes are the model’s predictions. We’d next test the detector on photos from another field. [More examples](03_failure_analysis.ipynb)

## Try it

Run from the repository root with Python 3.12 and Git installed.

```sh
python -m pip install -r requirements.txt
yolo predict model=models/trained/insect_detector.pt source=data/INSECT12C/val/img1005.jpg imgsz=640 conf=0.25 iou=0.45
```

This finds one insect and saves the photo with its box drawn.

<details>
<summary>Reproduce the results from saved models</summary>

Open the [final experiment notebook](03_deeper_insect_training.ipynb) with the Python environment you used above. Run the cells under **Settings**, **How we score a model**, and **How we make the results table and graphs**. Then run this cell.

```python
trained = Path("models/trained")
checkpoints = [
    ("Stock baseline", 0, stock_weights),
    ("Three epochs", 3, trained / "checkin_epoch_3.pt"),
    ("100 epochs, mosaic off", 100, trained / "plain_epoch_100.pt"),
    ("100 epochs, mosaic on", 100, trained / "mosaic_epoch_100.pt"),
]
output = Path("runs/validation_recheck")
table = compare_models(checkpoints, "val", output)
show_scores(table)
plot_validation(table, output)
```

The table and plots are saved in `runs/validation_recheck/`. The three-epoch model was also scored on test. [Test scores](results/final_insect_training/checkin_history.csv)

</details>

<details>
<summary>Sources and credits</summary>

**INSECT12C.** Everton Castelão Tetila, Fábio Amaral Godoy da Silveira, Anderson Bessa da Costa, Willian Paraguassu Amorim, Gilberto Astolfi, Hemerson Pistori, and Jayme Garcia Arnal Barbedo. “YOLO performance analysis for real-time detection of soybean pests.” *Smart Agricultural Technology* 7 (2024), 100405. The authors provide the data for academic research. Contact them for redistribution permission. [Paper](https://doi.org/10.1016/j.atech.2024.100405) · [Dataset revision](https://github.com/EvertonTetila/INSECT12C-Dataset/tree/ffa37d73b7a0bece6385236b336ab4c36497bc27) · [Authors’ download page](https://evertontetila.ws.ufgd.edu.br/Datasets/)

**YOLO-World.** Tianheng Cheng and colleagues introduced YOLO-World at CVPR 2024. We used Ultralytics’ implementation and AGPL-3.0 stock weights. [Paper](https://arxiv.org/abs/2401.17270) · [Model docs](https://docs.ultralytics.com/models/yolo-world) · [Weights](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s-worldv2.pt) · [License](https://www.ultralytics.com/license)

Ultralytics supplied the bus and soccer smoke-test images and the CLIP fork used to encode prompts. [Sample images](https://github.com/ultralytics/assets/tree/main/im) · [CLIP](https://github.com/ultralytics/CLIP/tree/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40)

</details>
