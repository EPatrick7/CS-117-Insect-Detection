"""Load the project's published reference runs and rebuild them on request."""

import json
import shutil
from importlib.metadata import version

import polars as pl
from ultralytics import YOLOWorld

from . import evaluation, training
from .settings import PUBLISHED_CONTROL_EPOCHS


CHECKIN_NAME = "3 Epoch Checkin Model"


def load_checkin(settings, *, rebuild=False):
    """Return the three-epoch history and checkpoint, using the published files by default."""
    saved_history = settings.results / "checkin_history.csv"
    weights = settings.trained / "checkin_epoch_3.pt"
    if not rebuild:
        if not weights.is_file():
            raise FileNotFoundError(weights)
        try:
            return pl.read_csv(saved_history), weights
        except (FileNotFoundError, pl.exceptions.PolarsError):
            print("Check-in history is unavailable. The saved model can still be evaluated.")
            return None, weights

    # Older check-in runs saved box losses each epoch and detection counts only at epoch 3.
    runs = settings.runs.parent
    old_weights = [
        runs / "insect_burst_experiments/finetune-3/weights/best.pt",
        runs / "deeper_insect_training/current_3ep/run/weights/last.pt",
    ]
    original = next((path for path in old_weights if path.is_file()), None)
    splits = ("train", "val", "test")
    if original is not None:
        weights = original
        history = pl.read_csv(weights.parents[1] / "results.csv").select(
            "epoch", pl.col("train/box_loss").alias("train_box_loss"),
            pl.col("val/box_loss").alias("val_box_loss"),
        )
    elif weights.is_file():
        history = pl.read_csv(saved_history).select("epoch", "train_box_loss", "val_box_loss")
    else:
        folder = training.train_model("checkin", 3, 1.0, settings, close_mosaic=10)
        weights = folder / "weights/last.pt"
        history = training.read_history(folder / "epoch_curves.csv", settings)
        splits = ("test",)  # The training callback already measured train and validation.

    if history["epoch"].to_list() != [1, 2, 3]:
        raise ValueError(f"Expected a three-epoch training history for {weights}.")
    model = YOLOWorld(str(weights))
    for split in splits:
        metrics = evaluation.evaluate(model, split, settings.confidence, settings.results / "checkin" / split, settings)
        for metric, value in evaluation.count_insects(metrics).items():
            history = history.with_columns(pl.Series(f"{split}_{metric}", [None, None, value]))
    history.write_csv(saved_history)
    return history, weights


def rank_originals(checkin_history, checkin_weights, plain, mosaic):
    """Rank the three trained baselines by recall, then precision, then earliest epoch."""
    if any(history is None for history in (checkin_history, plain.history, mosaic.history)):
        return None
    candidates = pl.DataFrame([
        evaluation.best_epoch(CHECKIN_NAME, checkin_history.tail(1), checkin_weights),
        evaluation.best_epoch("Plain training", plain.history, plain.best_weights),
        evaluation.best_epoch("Mosaic training", mosaic.history, mosaic.best_weights),
    ])
    return candidates.sort(
        ["recall", pl.col("precision").fill_null(0.0), "epoch"], descending=[True, True, False]
    )


def publish_originals(winner, checkin_weights, plain, mosaic, settings):
    """Export rebuilt baseline checkpoints and settings, then preview the selected detector."""
    if any(run.epochs != PUBLISHED_CONTROL_EPOCHS for run in (plain, mosaic)):
        raise ValueError(f"Published control checkpoints must have {PUBLISHED_CONTROL_EPOCHS} epochs.")
    share = settings.results / "share"
    for folder in (share, settings.trained):
        folder.mkdir(parents=True, exist_ok=True)

    detector = share / "insect_detector.pt"
    shutil.copy2(winner["checkpoint"], detector)
    metadata = dict(winner, weights=detector.name, ultralytics=version("ultralytics"), prompt="insect",
                    image_size=settings.image_size, confidence=settings.confidence,
                    nms_iou=settings.nms_iou, match_iou=evaluation.MATCH_IOU)
    (share / "model_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    checkin_destination = settings.trained / "checkin_epoch_3.pt"
    if checkin_weights.resolve() != checkin_destination.resolve():
        shutil.copy2(checkin_weights, checkin_destination)
    for name, run in (("plain", plain), ("mosaic", mosaic)):
        stem = f"{name}_epoch_{run.epochs}"
        best_name = f"{name}_best_recall.pt"
        shutil.copy2(run.final_weights, settings.trained / f"{stem}.pt")
        shutil.copy2(run.best_weights, settings.trained / best_name)

    shutil.copy2(detector, settings.trained / detector.name)
    del metadata["checkpoint"]  # The published metadata uses the portable weights filename.
    (settings.trained / "model_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    photo = next((settings.photos / "val").glob("*.jpg"))
    preview = YOLOWorld(str(detector)).predict(
        str(photo), imgsz=settings.image_size, conf=settings.confidence, iou=settings.nms_iou
    )
    print(f"Loaded {detector} and found {len(preview[0].boxes)} boxes on {photo.name}.")
    return detector


def comparison_controls(recipes, settings):
    """Load the published 100-epoch controls used in the final comparison tables."""
    if recipes and settings.epochs != PUBLISHED_CONTROL_EPOCHS:
        raise ValueError(f"Compare new recipes at the published {PUBLISHED_CONTROL_EPOCHS}-epoch budget.")
    labels = ("Combined except mosaic", "All four combined") if recipes else ("Mosaic off", "Mosaic on")
    if {"Stock", "Check-in", *labels}.intersection(recipes):
        raise ValueError("Give each new recipe a name distinct from the saved controls.")
    checkin = settings.trained / "checkin_epoch_3.pt"
    if not checkin.is_file():
        raise FileNotFoundError(checkin)
    controls = []
    for (name, mosaic), label in zip((("plain", 0.0), ("mosaic", 1.0)), labels):
        control = training.original_run(name, mosaic, settings)
        controls.append((label, control.history, control.final_weights))
    return controls
