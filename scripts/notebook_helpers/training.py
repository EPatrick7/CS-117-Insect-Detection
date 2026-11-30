"""Configure YOLO-World training and record comparable measurements after each epoch."""

import csv
import math
import random
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from ultralytics import YOLOWorld
from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg
from ultralytics.data.augment import Compose, Format, LetterBox, RandomFlip, RandomHSV, RandomLoadText
from ultralytics.models.yolo.world import WorldTrainer

from .evaluation import count_insects, evaluate
from .runs import file_sha256, run_recipes, save_checkpoint
from .settings import PUBLISHED_CONTROL_EPOCHS


# The original plain run kept HSV, horizontal flips, shifts and zoom at YOLO defaults.
# These zeros give the isolated experiments a common starting point.
AUGMENTATIONS = (
    "mosaic", "close_mosaic", "degrees", "translate", "scale", "shear", "perspective",
    "flipud", "fliplr", "hsv_h", "hsv_s", "hsv_v", "bgr", "mixup", "cutmix",
)
NO_AUGMENTATION = dict.fromkeys(AUGMENTATIONS, 0.0)
NO_AUGMENTATION.update(close_mosaic=0, multi_scale=0.0, copy_paste=0.0, augmentations=[])
COLOR_AND_FLIP = {"hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud"}


def uses_letterbox_image_pipeline(args):
    """Use deterministic geometry when only color or flips are enabled."""
    return all(getattr(args, key, None) == value for key, value in NO_AUGMENTATION.items()
               if key not in COLOR_AND_FLIP)


def use_letterbox_image_pipeline(dataset):
    """Pad deterministically when the recipe only changes color or flips images."""
    steps = [LetterBox(new_shape=dataset.imgsz, scaleup=False)]
    for transform in dataset.transforms.tolist():
        if isinstance(transform, RandomHSV) and any((transform.hgain, transform.sgain, transform.vgain)):
            steps.append(transform)
        elif isinstance(transform, RandomFlip) and transform.p:
            steps.append(transform)
        elif isinstance(transform, (RandomLoadText, Format)):
            steps.append(transform)
    if not isinstance(steps[-1], Format) or not isinstance(steps[-2], RandomLoadText):
        raise ValueError("Expected YOLO-World's text loader and detection formatter.")
    steps[-1].bgr = 0.0
    dataset.transforms = Compose(steps)


class InsectTrainer(WorldTrainer):
    """Train all species as the single text class insect."""

    best_recall_and_precision = (-1.0, -1.0)

    def get_dataset(self):
        data = super().get_dataset()
        data["names"] = {0: "insect"}  # Keep our prompt when YOLO merges the 12 species.
        return data

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train" and uses_letterbox_image_pipeline(self.args):
            use_letterbox_image_pipeline(ds)
        return ds


def score_epoch(trainer, settings):
    """Score the saved model, then restore the random state so training continues as before."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = [trainer.device.index or 0] if trainer.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            model = YOLOWorld(str(trainer.last))
            folder = trainer.save_dir / "epoch_scores"
            train = count_insects(evaluate(model, "train", settings.confidence, folder / "train", settings))
            val = count_insects(evaluate(model, "val", settings.confidence, folder / "val", settings))
            return train, val
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def record_epoch(trainer, settings):
    """Write fixed-threshold metrics and retain the best validation-recall checkpoint."""
    train, val = score_epoch(trainer, settings)
    row = {
        "epoch": trainer.epoch + 1,
        "confidence": settings.confidence, "nms_iou": settings.nms_iou, "image_size": settings.image_size,
        "train_box_loss": float(trainer.label_loss_items(trainer.tloss)["train/box_loss"]),
        "val_box_loss": float(trainer.metrics["val/box_loss"]),
    }
    for metric in train:
        row["train_" + metric] = train[metric]
        row["val_" + metric] = val[metric]

    with (trainer.save_dir / "epoch_curves.csv").open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)

    rank = (val["recall"], val["precision"])
    if rank > trainer.best_recall_and_precision:
        save_checkpoint(trainer.last, trainer.last.with_name("best_val_recall.pt"))
        trainer.best_recall_and_precision = rank


def read_history(csv_path, settings, *, expected_epochs=None):
    """Make sure a reopened run used the same scoring settings as the notebook."""
    history = pl.read_csv(csv_path)
    saved_settings = history.select("confidence", "nms_iou", "image_size").unique().rows()
    if saved_settings != [(settings.confidence, settings.nms_iou, settings.image_size)]:
        raise ValueError(f"Scoring settings differ in {csv_path}.")
    if expected_epochs is not None:
        metrics = ("tp", "fp", "fn", "recall", "precision", "mAP50", "box_loss")
        columns = [f"{split}_{metric}" for split in ("train", "val") for metric in metrics]
        if history["epoch"].to_list() != list(range(1, expected_epochs + 1)):
            raise ValueError(f"Expected epochs 1 through {expected_epochs} in {csv_path}.")
        values = history.select(pl.col(columns).cast(pl.Float64, strict=False)).to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid epoch measurements in {csv_path}.")
    return history


def train_model(name, epochs, mosaic, settings, *, close_mosaic=0, **augmentations):
    """Start with the pretrained YOLO-World weights, train for the requested epochs, and return the run folder."""
    model = YOLOWorld(str(Path(settings.stock_weights).resolve()))
    model.add_callback("on_model_save", partial(record_epoch, settings=settings))
    model.train(
        trainer=InsectTrainer, project=str(settings.runs), name=name, data=str(settings.dataset),
        epochs=epochs, batch=settings.batch_size, imgsz=settings.image_size, seed=settings.seed,
        mosaic=mosaic, close_mosaic=close_mosaic, single_cls=True,
        patience=0, save=True, val=True, workers=0, plots=False, **augmentations,
    )

    folder = Path(model.trainer.save_dir)
    read_history(folder / "epoch_curves.csv", settings, expected_epochs=epochs)
    weights = folder / "weights"
    best = weights / "best_val_recall.pt"
    save_checkpoint(best, best, strip=True)
    # The queue requires this final export before it can reuse a completed run.
    save_checkpoint(weights / "last.pt", weights / f"epoch_{epochs}.pt")
    print(f"Run folder: {folder}")
    return folder


class OriginalRun(NamedTuple):
    """Saved control checkpoints and their per-epoch measurements, when available."""

    history: pl.DataFrame | None
    final_weights: Path
    best_weights: Path
    epochs: int


def _control_history(name, final_weights, settings):
    """Read an optional history from a published CSV or the matching original run."""
    published = settings.histories / f"{name}_epoch_{PUBLISHED_CONTROL_EPOCHS}.csv"
    checksum = None
    for source in (published, *sorted(settings.runs.glob(f"{name}*/epoch_curves.csv"))):
        if not source.is_file():
            continue
        try:
            if source != published:
                if checksum is None:
                    checksum = file_sha256(final_weights)
                weights = source.parent / "weights"
                checkpoints = (weights / "last.pt", weights / f"epoch_{PUBLISHED_CONTROL_EPOCHS}.pt")
                if not any(p.is_file() and file_sha256(p) == checksum for p in checkpoints):
                    continue
            return read_history(source, settings, expected_epochs=PUBLISHED_CONTROL_EPOCHS)
        except (OSError, ValueError, pl.exceptions.PolarsError):
            continue
    print(f"{name}: per-epoch curve unavailable. The saved {PUBLISHED_CONTROL_EPOCHS}-epoch checkpoint is ready to evaluate.")
    return None


def original_run(name, mosaic, settings, *, retrain=False):
    """Return the history, final weights and best-recall weights for an original control."""
    if retrain:
        if settings.epochs != PUBLISHED_CONTROL_EPOCHS:
            raise ValueError(f"Reproducing the published controls requires {PUBLISHED_CONTROL_EPOCHS} epochs.")
        folder = train_model(name, settings.epochs, mosaic, settings)
        return OriginalRun(
            read_history(folder / "epoch_curves.csv", settings),
            folder / "weights/last.pt",
            folder / "weights/best_val_recall.pt",
            settings.epochs,
        )
    final_weights = settings.trained / f"{name}_epoch_{PUBLISHED_CONTROL_EPOCHS}.pt"
    best_weights = settings.trained / f"{name}_best_recall.pt"
    for weights in (final_weights, best_weights):
        if not weights.is_file():
            raise FileNotFoundError(f"Missing saved {name} checkpoint: {weights}")
    return OriginalRun(_control_history(name, final_weights, settings), final_weights, best_weights,
                       PUBLISHED_CONTROL_EPOCHS)


def _recipe(label, overrides, epochs):
    """Validate the augmentation options and fill in the plain-run defaults."""
    if not isinstance(label, str) or not label.strip() or not isinstance(overrides, Mapping):
        raise ValueError("Each recipe needs a nonempty label and a mapping of augmentation settings.")
    unknown = overrides.keys() - NO_AUGMENTATION.keys()
    if unknown:
        raise ValueError(f"{label}: unsupported detection augmentation(s): {unknown}")
    settings = {key: DEFAULT_CFG_DICT[key] for key in AUGMENTATIONS}
    settings.update(mosaic=0.0, close_mosaic=0)
    settings.update(overrides)
    for key, value in settings.items():
        if key == "augmentations":
            if value != []:
                raise ValueError(f"{label}: use augmentations=[] to disable optional Albumentations transforms.")
        elif key == "copy_paste" and value != 0:
            raise ValueError(f"{label}: copy_paste requires segmented objects; this dataset has boxes.")
        elif key == "close_mosaic":
            if type(value) is not int or not 0 <= value <= epochs:
                raise ValueError(f"{label}: close_mosaic must be an integer from 0 through {epochs}.")
        elif key == "scale" and isinstance(value, (tuple, list)):
            if (len(value) != 2 or any(type(v) not in (float, int) or not math.isfinite(v) for v in value)
                    or not 0 < value[0] <= value[1]):
                raise ValueError(f"{label}: scale bounds must be positive and ordered.")
            settings[key] = [float(v) for v in value]
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{label}: {key} requires a nonnegative finite number.")
        else:
            settings[key] = float(value)
    get_cfg(overrides=settings)  # Enforce the installed detector's parameter ranges.
    return settings


def train_augmentation_runs(recipes, settings):
    """Train the configured recipes in order, reusing completed runs with the same inputs."""
    prepared = {label: _recipe(label, changes, settings.epochs) for label, changes in recipes.items()}
    pipeline_versions = {}
    for label, augmentations in prepared.items():
        args = get_cfg(overrides=augmentations)
        if uses_letterbox_image_pipeline(args) and any(getattr(args, key) for key in COLOR_AND_FLIP):
            # Earlier isolated HSV/flip trials used a different padding transform.
            pipeline_versions[label] = "letterbox_before_hsv_and_flips_v1"
    return run_recipes(prepared, pipeline_versions, settings, train_model)
