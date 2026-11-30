"""Save detector checkpoints and identify completed training runs that can be reused."""

import csv
import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
import zlib
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import yaml
from ultralytics.data.base import BaseDataset
from ultralytics.data.utils import check_det_dataset, img2label_paths
from ultralytics.utils.torch_utils import strip_optimizer


def file_sha256(path):
    """Identify a checkpoint or input file by its contents."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_sha256(dataset, split):
    """Hash the detector's ordered image list, image bytes and paired YOLO labels."""
    spec = check_det_dataset(dataset, autodownload=False, split=split)
    # Use the installed validator's file discovery, including its handling
    # of directories, manifests, and relative paths. No images are decoded.
    images = BaseDataset.get_img_files(SimpleNamespace(fraction=1.0, prefix=""), spec[split])
    digest = hashlib.sha256()
    digest.update(json.dumps([spec["names"], spec["channels"]], sort_keys=True).encode())
    for image, label in zip(images, img2label_paths(images)):
        entry = [Path(image).name, file_sha256(image),
                 file_sha256(label) if Path(label).is_file() else None]
        digest.update(json.dumps(entry).encode() + b"\n")
    return digest.hexdigest()


def _intact_checkpoint(path):
    """Read the torch archive's directory and verify every stored member's CRC."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            return (any(name.endswith("/data.pkl") for name in names)
                    and any("/data/" in name for name in names)
                    and archive.testzip() is None)
    except (OSError, EOFError, RuntimeError, zipfile.BadZipFile, zlib.error):
        return False


def save_checkpoint(source, destination, *, strip=False):
    """Publish a complete checkpoint atomically, optionally stripping optimizer state."""
    destination = Path(destination)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".pt", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        if strip:
            if not strip_optimizer(source, s=temporary):
                raise ValueError(f"Could not strip optimizer from {source}.")
        else:
            shutil.copy2(source, temporary)
        if not _intact_checkpoint(temporary):
            raise ValueError(f"Incomplete checkpoint from {source}.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def completed_run(folder, expected, scoring):
    """Check that all epochs were scored and both exported checkpoints are intact."""
    try:
        args = yaml.safe_load((folder / "args.yaml").read_text(encoding="utf-8"))
        args["data"] = str(Path(args["data"]).resolve())
        model = Path(args["model"])
        if not model.is_absolute() and model.resolve() != Path(expected["model"]):
            # Original runs stored weights relative to the folder containing insect12c.yaml.
            model = Path(args["data"]).parent / model
        args["model"] = str(model.resolve())
        if any(args.get(key) != value for key, value in expected.items()):
            return False
        with (folder / "epoch_curves.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        epochs = expected["epochs"]
        if [int(row["epoch"]) for row in rows] != list(range(1, epochs + 1)):
            return False
        metrics = ("box_loss", "tp", "fp", "fn", "recall", "precision", "mAP50")
        for row in rows:
            if any(float(row[key]) != value for key, value in scoring.items()):
                return False
            if not all(math.isfinite(float(row[f"{split}_{m}"])) for split in ("train", "val") for m in metrics):
                return False
        weights = folder / "weights"
        final = weights / f"epoch_{epochs}.pt"
        return (_intact_checkpoint(final) and _intact_checkpoint(weights / "best_val_recall.pt")
                and file_sha256(final) == file_sha256(weights / "last.pt"))
    except (OSError, ValueError, KeyError, TypeError, csv.Error, yaml.YAMLError):
        return False


def run_recipes(prepared, pipeline_versions, settings, train_model):
    """Return each recipe's completed run folder, training in order when necessary."""
    if not prepared:
        return {}
    common = dict(epochs=settings.epochs, batch=settings.batch_size, imgsz=settings.image_size, seed=settings.seed,
                  data=str(Path(settings.dataset).resolve()), model=str(Path(settings.stock_weights).resolve()),
                  single_cls=True, patience=0, val=True, save=True, workers=0)
    scoring = dict(confidence=settings.confidence, nms_iou=settings.nms_iou, image_size=settings.image_size)
    inputs = {key: file_sha256(common[key]) for key in ("model", "data")}
    inputs.update({split: split_sha256(settings.dataset, split) for split in ("train", "val")})

    root = Path(settings.runs).resolve() / "augmentations"
    completed = {}
    for label, augmentations in prepared.items():
        expected = {**common, **augmentations}
        signature = [expected, scoring, inputs, version("ultralytics")]
        if label in pipeline_versions:
            signature.append(pipeline_versions[label])
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40] or "recipe"
        stem = f"{slug}-{digest}"
        attempt_name = re.compile(rf"{re.escape(stem)}(?:-\d+)?")
        folder = None
        for attempt in sorted(root.glob(f"{stem}*")):
            if attempt_name.fullmatch(attempt.name) and completed_run(attempt, expected, scoring):
                folder = attempt
                print(f"Reusing {label}: {folder}")
                break
        if folder is None:
            new_run = train_model(f"augmentations/{stem}", settings.epochs, settings=settings, **augmentations)
            folder = Path(new_run).resolve()
            if folder.parent != root or not attempt_name.fullmatch(folder.name):
                raise RuntimeError(f"{label}: trainer returned an unexpected run directory: {folder}.")
            if not completed_run(folder, expected, scoring):
                raise RuntimeError(f"{label}: training did not produce a complete matching run in {root}.")
        completed[label] = folder
    return completed
