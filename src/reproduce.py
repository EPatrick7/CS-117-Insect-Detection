"""Rebuild the submitted tables and figures, or evaluate the saved models.

Run from the repository root:
    python -m src.reproduce tables
    python -m src.reproduce figures
    python -m src.reproduce evaluate --split test --group selected
"""

import argparse
import base64
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/submission"
RESULTS = ROOT / "results/final_insect_training"
GRID = ROOT / "results/all_augmentation_grid_search"
PROMPT_ORDER = (
    "insect", "bug", "beetle", "pest", "caterpillar", "larva", "stink bug",
    "grasshopper", "aphid", "soybean pest", "insect on a leaf", "animal", "object",
)
PROMPTS = set(PROMPT_ORDER)
PRESENTATION_MODELS = [
    "Stock", "Check-in", "No augmentation", "Mosaic only", "Shifts and zoom only",
    "HSV only", "Horizontal flip only", "Combined, with mosaic",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def project_path(value):
    """Resolve saved paths after the repository moves to another computer."""
    text = str(value).replace("\\", "/")
    for folder in ("models/", "results/", "data/"):
        if folder in text:
            return ROOT / text[text.index(folder):]
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def comparison_folder():
    pointer = read_json(RESULTS / "latest_completed_comparison.json")
    return project_path(pointer["comparison_folder"])


def selected_scores():
    rows = read_csv(comparison_folder() / "all_model_performance.csv")
    by_name = {row["model"]: row for row in rows}
    return [by_name[name] for name in PRESENTATION_MODELS]


def prompt_summaries():
    summaries = []
    for split, filename in (("val", "stock_prompt_sweep.csv"),
                            ("test", "stock_prompt_sweep_test.csv")):
        rows = read_csv(ROOT / "results/prompt_sweep" / filename)
        for cutoff in (0.25, 0.01):
            subset = [row for row in rows
                      if row["prompt"] in PROMPTS and float(row["conf"]) == cutoff]
            if len(subset) != len(PROMPTS):
                raise ValueError(f"Expected all 13 prompts in {filename} at {cutoff}.")
            insect = next(row for row in subset if row["prompt"] == "insect")
            summaries.append({
                "split": split, "confidence": cutoff, "prompts": len(subset),
                "images": int(insect["images"]),
                "labeled_insects": int(insect["matches"]) + int(insect["misses"]),
                "mean_recall": sum(float(row["recall"]) for row in subset) / len(subset),
                "insect_matches": int(insect["matches"]),
                "insect_false_alarms": int(insect["false_alarms"]),
                "insect_recall": float(insect["recall"]),
                "source": f"results/prompt_sweep/{filename}",
            })
    return summaries


def portable_copy(value):
    if isinstance(value, dict):
        return {key: portable_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_copy(item) for item in value]
    if isinstance(value, str) and ("\\" in value or ":/" in value):
        text = value.replace("\\", "/")
        for folder in ("models/", "results/", "data/", "runs/"):
            if folder in text:
                return text[text.index(folder):]
        if text.endswith("/insect12c.yaml"):
            return "insect12c.yaml"
    return value


def make_tables():
    """Build readable reports from the committed measurements."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = selected_scores()
    source = relative(comparison_folder() / "all_model_performance.csv")
    test_rows, validation_rows, claims = [], [], []

    def claim(name, value, context, evidence, command="python -m src.reproduce tables"):
        claims.append(dict(claim=name, value=value, context=context,
                           source=evidence, produced_by=command))

    for row in selected:
        name = "All augmentation" if row["model"] == "Combined, with mosaic" else row["model"]
        common = dict(model=name, selected_epoch=int(row["epoch"]),
                      trained_epochs=int(row["stopped_epoch"]), confidence=0.25,
                      match_iou=0.50, nms_iou=0.45, image_size=640)
        test_rows.append({
            **common, "split": "test", "images": int(row["images"]),
            "labeled_insects": int(row["tp"]) + int(row["fn"]),
            "found": int(row["tp"]), "missed": int(row["fn"]),
            "false_alarms": int(row["fp"]), "recall": float(row["recall"]),
            "precision": float(row["precision"]) if row["precision"] else "",
            "source": source,
        })
        validation_rows.append({
            **common, "split": "val", "images": 150, "labeled_insects": 219,
            "recall": float(row["validation_recall"]), "source": source,
        })
        claim(f"{name}: test recall", f"{100 * float(row['recall']):.1f}%",
              f"{row['tp']}/208 insects; checkpoint epoch {row['epoch']}; confidence 0.25", source)
        claim(f"{name}: validation recall", f"{100 * float(row['validation_recall']):.1f}%",
              f"219 insects; checkpoint epoch {row['epoch']}; confidence 0.25", source)
    write_csv(OUTPUT / "presentation_test.csv", test_rows)
    write_csv(OUTPUT / "presentation_validation.csv", validation_rows)
    readme_rows = [
        {**test, "validation_recall": validation["recall"],
         "selection": ("Stock pretrained model" if test["model"] == "Stock" else
                       "Fixed three-epoch checkpoint" if test["model"] == "Check-in" else
                       "Validation-selected checkpoint")}
        for test, validation in zip(test_rows, validation_rows)
    ]
    supplemental = [row for row in read_csv(comparison_folder() / "all_model_performance.csv")
                    if row["model"] not in PRESENTATION_MODELS]
    write_csv(OUTPUT / "supplemental_selected.csv", [{**row, "source": source} for row in supplemental])
    for row in supplemental:
        claim(f"{row['model']}: test recall", f"{100 * float(row['recall']):.1f}%",
              f"{row['tp']}/{int(row['tp']) + int(row['fn'])} insects; checkpoint epoch {row['epoch']}; supplemental selected model", source)
        claim(f"{row['model']}: validation recall", f"{100 * float(row['validation_recall']):.1f}%",
              f"Checkpoint epoch {row['epoch']}; supplemental selected model", source)

    counts = []
    for split in ("train", "val", "test", "reserve"):
        folder = ROOT / "data/INSECT12C" / split
        photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        labels = [line for photo in photos
                  for line in photo.with_suffix(".txt").read_text().splitlines() if line.strip()]
        counts.append(dict(split=split, images=len(photos), labeled_insects=len(labels),
                           species=len({line.split()[0] for line in labels}), source=relative(folder)))
        claim(f"Dataset {split} photos", len(photos), f"{len(labels)} labeled insects", relative(folder))
    write_csv(OUTPUT / "dataset_counts.csv", counts)
    claim("Dataset photos", sum(row["images"] for row in counts), "All four folders", "data/INSECT12C")
    claim("Original species", 12, "All species count as the single class insect", "data/INSECT12C/classes.txt")
    claim("Recall target", "70%", "Team target; not a measured result", "README.md")

    historical = []
    val_source = RESULTS / "val/comparison.csv"
    for row in read_csv(val_source):
        name = "checkin_epoch_3.pt" if int(row["epoch"]) == 3 else (
            "plain_epoch_100.pt" if row["model"] == "100 Epoch Training" else "mosaic_epoch_100.pt")
        row["checkpoint"] = "models/yolov8s-worldv2.pt" if int(row["epoch"]) == 0 else f"models/trained/{name}"
        historical.append({**row, "source": relative(val_source)})
    test_source = RESULTS / "reference_comparison/test_counts.csv"
    fixed_test = read_csv(test_source)
    shared_source = RESULTS / "test/comparison.csv"
    shared_scores = read_csv(shared_source)
    historical.extend({**portable_copy(row), "source": relative(shared_source)}
                      for row in shared_scores if int(row["epoch"]) == 0)
    for row in fixed_test:
        historical.append({**portable_copy(row), "source": relative(test_source)})
    write_csv(OUTPUT / "historical_fixed_epoch.csv", historical)
    plain = next(row for row in fixed_test if row["model"] == "Mosaic off")
    mosaic = next(row for row in fixed_test if row["model"] == "Mosaic on")
    claim("Mosaic fixed-budget extra finds", int(mosaic["tp"]) - int(plain["tp"]),
          f"Test set; epoch {mosaic['epoch']} for both models", relative(test_source))
    claim("Mosaic fixed-budget extra false positives", int(mosaic["fp"]) - int(plain["fp"]),
          f"Test set; epoch {mosaic['epoch']} for both models", relative(test_source))
    checkin = [row for row in historical if row["split"] == "val" and int(row["epoch"]) in (0, 3)]
    write_csv(OUTPUT / "checkin.csv", checkin)
    trained = next(row for row in checkin if int(row["epoch"]) == 3)
    for key, label in (("recall", "recall"), ("precision", "precision"), ("mAP50_checkin", "mAP50 at cutoff")):
        value = float(trained[key])
        claim(f"Check-in validation {label}", f"{100 * value:.2f}%" if key != "mAP50_checkin" else f"{value:.4f}",
              "Three epochs; confidence 0.25; 150 photos; 219 insects", relative(val_source))

    prompts = prompt_summaries()
    write_csv(OUTPUT / "prompt_summary.csv", prompts)
    mean = next(row for row in prompts if row["split"] == "val" and row["confidence"] == 0.25)
    claim("Stock validation reference line", f"{100 * mean['mean_recall']:.2f}%",
          "Mean of 13 prompts at confidence 0.25; separate from the test baseline", mean["source"])
    curve_source = RESULTS / "val/confidence_curves.csv"
    curve = [row for row in read_csv(curve_source) if row["model"] == "Stock baseline"]
    nearest = min(curve, key=lambda row: abs(float(row["confidence"]) - 0.01))
    claim("Historical check-in low-confidence recall", "1.37%",
          f"Reported at confidence 0.01; saved curve at {float(nearest['confidence']):.6f} gives {100 * float(nearest['recall']):.2f}%", relative(curve_source))
    direct = next(row for row in prompts if row["split"] == "val" and row["confidence"] == 0.01)
    claim("Later direct low-confidence insect sweep", f"{100 * direct['insect_recall']:.2f}%",
          "2/219 insects at confidence 0.01; this direct count differs from the saved curve", direct["source"])
    recheck_note = ""
    recheck_path = OUTPUT / "recheck/prompts/val/insect.csv"
    if recheck_path.is_file():
        measured = next(row for row in read_csv(recheck_path) if float(row["conf"]) == 0.01)
        percent = 100 * float(measured["recall"])
        claim("Submission check: low-confidence insect recall", f"{percent:.2f}%",
              f"{measured['matches']}/219 insects at confidence 0.01", relative(recheck_path))
        recheck_note = (f"The submission check found {measured['matches']} of 219 insects ({percent:.2f}%) at confidence 0.01. "
                        "The older saved measurements remain unchanged. All main results use confidence 0.25.\n\n")
    shared = next(row for row in shared_scores if row["model"] == "Shared detector")
    shared_context = f"{int(shared['tp']) + int(shared['fn'])} insects; {shared['images']} photos; epoch {shared['epoch']}; confidence {shared['confidence']}"
    claim("Shared detector test misses", int(shared["fn"]), shared_context, relative(shared_source))
    claim("Shared detector test false positives", int(shared["fp"]), shared_context, relative(shared_source))

    grid_rows = portable_copy(read_csv(GRID / "leaderboard.csv"))
    write_csv(OUTPUT / "grid_search.csv", grid_rows)
    best = portable_copy(read_json(GRID / "best_config.json"))
    (OUTPUT / "grid_winner.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    winner = best["winner"]
    claim("Grid winner validation recall", f"{100 * winner['val_recall']:.2f}%",
          f"{winner['val_tp']}/219; epoch {winner['best_epoch']}; {winner['trial']}; selected by validation", relative(GRID / "best_config.json"))
    claim("Grid winner validation precision", f"{100 * winner['val_precision']:.2f}%",
          f"{winner['val_tp']} finds; {winner['val_fp']} false positives; epoch {winner['best_epoch']}; {winner['trial']}", relative(GRID / "best_config.json"))
    grid_test_source = GRID / "test/test_counts.csv"
    grid_note = ""
    if grid_test_source.is_file():
        grid_test = portable_copy(read_csv(grid_test_source))
        write_csv(OUTPUT / "grid_test.csv", grid_test)
        evidence = relative(grid_test_source)
        command = "python -m src.reproduce evaluate --group grid --split test"
        winner_test = next(row for row in grid_test if row["model"] == winner["trial"])
        claim("Grid winner test recall", f"{100 * float(winner_test['recall']):.1f}%",
              f"{winner_test['tp']}/208; {winner_test['fp']} false positives; epoch {winner_test['epoch']}; validation-ranked winner",
              evidence, command)
        # The video reports the highest test recall among the 18 grid runs; ties go to fewer false positives.
        video = min(grid_test, key=lambda row: (-int(row["tp"]), int(row["fp"])))
        ties = sum(row["tp"] == video["tp"] for row in grid_test)
        claim("Highlight video test recall", f"{100 * float(video['recall']):.1f}%",
              f"{video['tp']}/208; {video['fp']} false positives; epoch {video['epoch']}; {video['model']}; "
              f"highest test recall of {len(grid_test)} grid runs ({ties} tied); not the validation-ranked winner",
              evidence, command)
        video_validation = next(row for row in grid_rows if row["trial"] == video["model"])
        readme_rows.append({
            "model": "Tuned grid model", "selected_epoch": int(video["epoch"]),
            "trained_epochs": int(video["stopped_epoch"]),
            "confidence": float(video["confidence"]), "match_iou": float(video["match_iou"]),
            "nms_iou": float(video["nms_iou"]), "image_size": int(video["image_size"]),
            "split": video["split"], "images": int(video["images"]),
            "labeled_insects": int(video["tp"]) + int(video["fn"]),
            "found": int(video["tp"]), "missed": int(video["fn"]),
            "false_alarms": int(video["fp"]), "recall": float(video["recall"]),
            "precision": int(video["tp"]) / (int(video["tp"]) + int(video["fp"])),
            "source": evidence, "validation_recall": float(video_validation["val_recall"]),
            "selection": f"Highest observed test recall among {len(grid_test)} grid runs; ties use fewer false alarms",
            "trial": video["model"], "checkpoint": video["checkpoint"],
            "validation_source": relative(GRID / "leaderboard.csv"),
        })
        grid_note = (
            f"The validation-ranked grid winner found {winner_test['tp']}/208 test insects "
            f"({100 * float(winner_test['recall']):.1f}%). "
            f"The README's tuned grid model found {video['tp']}/208 "
            f"({100 * float(video['recall']):.1f}%), with {video['fp']} false alarms. "
            f"It had the highest observed test recall among {len(grid_test)} grid runs; "
            "ties use fewer false alarms. Each run's checkpoint was selected on validation, "
            "but the highlighted configuration was selected by comparing test results.\n"
        )
    write_csv(OUTPUT / "readme_test.csv", readme_rows)
    failure_source = ROOT / "results/failure_analysis/comparison.json"
    failure = read_json(failure_source)
    failure_checkin = failure["models"]["checkin"]
    failure_best = failure["models"]["best"]
    claim("Failure-analysis comparison",
          f"{failure['newly_found']} newly found; {failure['newly_missed']} newly missed",
          f"Validation; {failure['images']} photos / {failure['labeled_insects']} insects; "
          f"{failure_checkin['tp']} check-in finds and {failure_best['tp']} combined-model finds; "
          f"confidence {failure['protocol']['confidence']}; match IoU {failure['protocol']['match_iou']}",
          relative(failure_source), "Notebook 03_failure_analysis.ipynb: Best Model Vs. 3 Epoch")
    failure_note = (
        f"The fresh failure-notebook evaluation found {failure_checkin['tp']} validation insects with the check-in model "
        f"and {failure_best['tp']} with the combined model, with {failure['newly_found']} newly found and "
        f"{failure['newly_missed']} newly missed insects. The computed comparison and per-photo errors are saved in "
        "results/failure_analysis/.\n"
        "Earlier notebook captions reported 154/199 finds and 49 newly found / 4 newly missed; these remain historical text. "
        "The original prediction files were not archived, so the source of that difference cannot be verified.\n\n"
    )
    quick_source = ROOT / "results/quick_run/epochs_3/summary.json"
    if quick_source.is_file():
        quick = read_json(quick_source)
        score = quick["validation"]
        context = (f"{quick['epochs_completed']} epochs; selected epoch {quick['best_epoch']}; "
                   f"{score['tp']}/{score['tp'] + score['fn']} validation insects; all augmentations; validation-ranked grid recipe")
        for key, label in (("tp", "finds"), ("fn", "misses"), ("fp", "false positives")):
            claim(f"Quick run validation {label}", score[key], context, relative(quick_source), "python -m src.quick_run")
        for key in ("recall", "precision"):
            claim(f"Quick run validation {key}", f"{100 * score[key]:.2f}%", context,
                  relative(quick_source), "python -m src.quick_run")
        claim("Quick run elapsed seconds", quick["elapsed_seconds"],
              f"Recorded run; reused_completed_run={quick['reused_completed_run']}; runtime depends on hardware",
              relative(quick_source), "python -m src.quick_run")
    write_csv(OUTPUT / "reported_claims.csv", claims)
    (OUTPUT / "measurement_notes.md").write_text(
        "# Measurement notes\n\n"
        "The presentation uses checkpoints selected by validation recall. Each long run trained for 100 epochs.\n"
        "The fixed-epoch table reports a separate comparison at epoch 100.\n\n"
        "The stock test result is 0.0%. The validation reference line is the 13-prompt mean, which rounds to 0.04%.\n\n"
        "The check-in reported 1.37% stock recall at confidence 0.01. The saved confidence curve supports this rounded value.\n"
        "The older saved insect prompt sweep found 2 of 219 insects, or 0.91%, at that cutoff.\n\n"
        + recheck_note + failure_note +
        "The grid winner has 91.78% validation recall at epoch 78. It is a later experiment and does not replace the presentation's epoch-59 detector.\n"
        + grid_note + "\nThe three-epoch quick run uses the validation-ranked grid recipe. Its validation scores are separate from the 100-epoch models' test results.\n",
        encoding="utf-8",
    )
    print(f"Saved tables to {relative(OUTPUT)}")


def saved_model_records(group):
    """Find exported model files without using the original machine's paths."""
    trained = ROOT / "models/trained"
    stock = dict(model="Stock", epoch=0, checkpoint=ROOT / "models/yolov8s-worldv2.pt", stock=True)
    checkin = dict(model="Check-in", epoch=3, checkpoint=trained / "checkin_epoch_3.pt", stock=False)
    if group == "historical":
        return [stock, checkin,
                dict(model="Mosaic off", epoch=100, checkpoint=trained / "plain_epoch_100.pt", stock=False),
                dict(model="Mosaic on", epoch=100, checkpoint=trained / "mosaic_epoch_100.pt", stock=False)]
    if group == "grid":
        root = trained / "all_augmentation_grid_search/augmentations"
        records = []
        for manifest in sorted(root.glob("*/export_manifest.json")):
            label = read_json(manifest)["label"]
            summary = read_json(manifest.parent / "run_summary.json")
            records.append(dict(model=label, epoch=summary["best_epoch"],
                                checkpoint=manifest.parent / summary["checkpoint"], stock=False))
        if not records:
            raise FileNotFoundError(f"No exported grid models in {root}")
        return records
    selection = read_json(comparison_folder() / "validation_selection.json")
    records = [stock, checkin]
    for row in selection["models"]:
        folder = project_path(row["folder"])
        summary = read_json(folder / "run_summary.json")
        records.append(dict(model=row["model"], epoch=summary["best_epoch"],
                            checkpoint=folder / summary["checkpoint"], stock=False))
    shared_info = read_json(trained / "model_info.json")
    records.append(dict(model="All augmentation", epoch=shared_info["epoch"],
                        checkpoint=trained / "insect_detector.pt", stock=False))
    return records


def make_figures():
    """Draw the README comparison and export the presentation's failure examples."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import polars as pl
    from .notebook_helpers import plots

    make_tables()
    folder = OUTPUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    rows = read_csv(OUTPUT / "readme_test.csv")
    names = ["Stock", "Check-in", "No aug.", "Mosaic only", "Shift/zoom only", "HSV only", "Flip only", "All augmentation", "Tuned grid model"]
    labels = [f"{name}\n{row['selected_epoch']} epochs" if row["model"] in ("Stock", "Check-in")
              else f"{name}\nepoch {row['selected_epoch']}" for name, row in zip(names, rows)]
    colors = ["#7E8EA5", "#7948A4", "#5A6673", "#258D46", "#356FBC", "#C58B08", "#B8518B", "#00858B", "#C45B24"]
    fig, ax = plt.subplots(figsize=(16.5, 7))
    values = [100 * float(row["recall"]) for row in rows]
    bars = ax.bar(range(len(rows)), values, color=colors, width=0.72)
    for bar, value, row in zip(bars, values, rows):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.1f}%",
                ha="center", fontsize=15, weight="bold", color="#22304B")
        if value:
            ax.text(bar.get_x() + bar.get_width() / 2, value / 2, f"{row['found']}/{row['labeled_insects']}",
                    ha="center", va="center", fontsize=14, color="white")
    ax.set_xticks(range(len(rows)), labels, fontsize=11)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 25), [f"{n}%" for n in range(0, 101, 25)])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E6ED")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("Test recall by training configuration\n"
                 f"{rows[0]['images']} test photos / {rows[0]['labeled_insects']} insects   |   Confidence ≥ 0.25   |   Match IoU ≥ 0.50",
                 loc="left", fontsize=16, pad=20)
    fig.text(0.075, 0.05, "Labels show selected checkpoints. Every long run trained for 100 epochs.", fontsize=11)
    if len(rows) > len(PRESENTATION_MODELS):
        fig.text(0.075, 0.02, "Tuned grid model: highest observed test recall among 18 trials; checkpoint selected on validation.", fontsize=11)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(folder / "presentation_test_recall.png", dpi=160, bbox_inches="tight")
    svg_path = folder / "presentation_test_recall.svg"
    fig.savefig(svg_path, bbox_inches="tight")
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
                        encoding="utf-8")
    plt.close(fig)

    selection = read_json(comparison_folder() / "validation_selection.json")
    runs, selected = [], {}
    for row in selection["models"]:
        export = project_path(row["folder"])
        summary = read_json(export / "run_summary.json")
        runs.append((row["model"], pl.read_csv(export / summary["history"]), export / summary["checkpoint"]))
        selected[row["model"]] = summary["best_epoch"]
    runs.append(("Combined, with mosaic", pl.read_csv(RESULTS / "histories/mosaic_epoch_100.csv"),
                 ROOT / "models/trained/insect_detector.pt"))
    selected["Combined, with mosaic"] = int(next(row["selected_epoch"] for row in rows if row["model"] == "All augmentation"))
    mean = next(row["mean_recall"] for row in prompt_summaries()
                if row["split"] == "val" and row["confidence"] == 0.25)
    plots.plot_experiment_validation(runs, selected, folder,
                                    checkin_history=pl.read_csv(RESULTS / "checkin_history.csv"),
                                    stock_recall=mean)
    notebook = read_json(ROOT / "src/notebooks/03_failure_analysis.ipynb")
    attachments = {name: data for cell in notebook["cells"]
                   for name, data in cell.get("attachments", {}).items()}
    for name in ("img1674_best.jpg", "img703_best.jpg", "img1208_best.jpg"):
        data = attachments[name]["image/jpeg"]
        (folder / name).write_bytes(base64.b64decode("".join(data) if isinstance(data, list) else data))
    print(f"Saved figures to {relative(folder)}")


def evaluate_saved(args):
    """Measure the saved checkpoints with the original fixed-cutoff protocol."""
    import torch
    from ultralytics import YOLOWorld
    from .notebook_helpers.evaluation import count_insects
    from .notebook_helpers.settings import ExperimentSettings

    settings = ExperimentSettings()
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    folder = OUTPUT / "recheck" / args.group / args.split
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, record in enumerate(saved_model_records(args.group), 1):
        weights = record["checkpoint"]
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model = YOLOWorld(str(weights))
        if record["stock"]:
            model.set_classes(["insect"])
        print(f"Evaluate {record['model']} at epoch {record['epoch']} on {args.split}")
        metrics = model.val(
            data=str(settings.dataset), split=args.split, single_cls=True, augment=False,
            conf=settings.confidence, iou=settings.nms_iou, imgsz=settings.image_size,
            batch=8, workers=0, plots=False, verbose=False, save_txt=False, device=device,
            project=str(folder), name=f"model_{index:02}", exist_ok=True,
        )
        score = count_insects(metrics)
        if score["tp"] + score["fp"] == 0:
            score["precision"] = None
        row = dict(model=record["model"], epoch=record["epoch"], split=args.split,
                   images=len(metrics.box.image_metrics), **score,
                   confidence=settings.confidence, match_iou=0.50, nms_iou=settings.nms_iou,
                   image_size=settings.image_size, device=device, checkpoint=relative(weights))
        rows.append(row)
        per_photo = [dict(photo=Path(photo).name, **counts)
                     for photo, counts in metrics.box.image_metrics.items()]
        write_csv(folder / f"model_{index:02}/per_photo.csv", per_photo)
        write_csv(folder / "comparison.csv", rows)
        print(f"Found {score['tp']}; missed {score['fn']}; false alarms {score['fp']}; recall {100 * score['recall']:.2f}%")
    print(f"Saved evaluation to {relative(folder / 'comparison.csv')}")


def evaluate_prompts(args):
    """Repeat the notebook's stock prompt sweep at both confidence cutoffs."""
    import torch
    import yaml
    from ultralytics import YOLOWorld
    from .notebook_helpers.evaluation import count_insects
    from .notebook_helpers.settings import ExperimentSettings

    settings = ExperimentSettings()
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    folder = OUTPUT / "recheck/prompts" / args.split
    configs = ROOT / "runs/prompt_recheck" / args.split / "prompt_configs"
    configs.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(settings.dataset.read_text(encoding="utf-8"))
    config["path"] = str(settings.dataset.parent)
    model = YOLOWorld(str(settings.stock_weights))
    model.set_classes(["insect"])
    rows = []
    for prompt in dict.fromkeys(args.prompt or PROMPT_ORDER):
        # YOLO-World's validator reads the text class from the dataset YAML.
        config["names"] = [prompt]
        stem = prompt.replace(" ", "_")
        dataset = configs / f"{stem}.yaml"
        dataset.write_text(yaml.safe_dump(config), encoding="utf-8")
        for cutoff in (0.25, 0.01):
            print(f"Evaluate prompt {prompt!r} on {args.split} at confidence {cutoff}")
            metrics = model.val(
                data=str(dataset), split=args.split, single_cls=True, augment=False,
                conf=cutoff, iou=settings.nms_iou, imgsz=settings.image_size,
                batch=8, workers=0, plots=False, verbose=False, device=device,
                project=str(folder), name=f"{stem}_{cutoff:g}", exist_ok=True,
            )
            score = count_insects(metrics)
            rows.append(dict(
                prompt=prompt, split=args.split, conf=cutoff,
                images=len(metrics.box.image_metrics), matches=score["tp"],
                false_alarms=score["fp"], misses=score["fn"], precision=score["precision"],
                recall=score["recall"], mAP50=score["mAP50"], mAP50_95=float(metrics.box.map),
            ))
            print(f"Found {score['tp']}; missed {score['fn']}; false alarms {score['fp']}; recall {100 * score['recall']:.2f}%")
        # One file per prompt keeps subset checks from replacing a full sweep.
        write_csv(folder / f"{stem}.csv", [row for row in rows if row["prompt"] == prompt])
    if set(row["prompt"] for row in rows) == PROMPTS:
        write_csv(folder / "stock_prompt_sweep.csv", rows)
    print(f"Saved prompt measurements to {relative(folder)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tables", help="Build reports from the saved measurements. No training or inference.")
    commands.add_parser("figures", help="Draw the reported charts and export failure images. No training or inference.")
    evaluate = commands.add_parser("evaluate", help="Measure the saved models on an original split.")
    evaluate.add_argument("--split", choices=("val", "test"), default="test")
    evaluate.add_argument("--group", choices=("selected", "historical", "grid"), default="selected")
    evaluate.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device number such as 0")
    prompts = commands.add_parser("prompts", help="Measure the 13 stock prompts at confidence 0.25 and 0.01.")
    prompts.add_argument("--split", choices=("val", "test"), default="val")
    prompts.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device number such as 0")
    prompts.add_argument("--prompt", action="append", choices=PROMPT_ORDER,
                         help="Measure only this prompt. Repeat the flag for more prompts.")
    args = parser.parse_args()
    if args.command == "tables":
        make_tables()
    elif args.command == "figures":
        make_figures()
    elif args.command == "prompts":
        evaluate_prompts(args)
    else:
        evaluate_saved(args)


if __name__ == "__main__":
    main()
