"""Save detector checkpoints and identify completed training runs that can be reused."""

import csv
import ctypes
import gc
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import zipfile
import zlib
from importlib.metadata import version
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import yaml
import torch
from ultralytics.data.base import BaseDataset
from ultralytics.data.utils import check_det_dataset, img2label_paths
from ultralytics.utils.torch_utils import strip_optimizer

from .exports import export_completed_run, load_exported_runs, portable_signature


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


def completed_run(folder, expected, scoring, *, recall_patience=0):
    """Verify a finished fixed-budget or validation-patience run and its checkpoints."""
    if type(recall_patience) is not int or recall_patience < 0:
        return False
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
        actual = len(rows)
        if not 1 <= actual <= epochs or (not recall_patience and actual != epochs):
            return False
        if [int(row["epoch"]) for row in rows] != list(range(1, actual + 1)):
            return False
        metrics = ("box_loss", "tp", "fp", "fn", "recall", "precision", "mAP50")
        for row in rows:
            if any(float(row[key]) != value for key, value in scoring.items()):
                return False
            if not all(math.isfinite(float(row[f"{split}_{m}"])) for split in ("train", "val") for m in metrics):
                return False
        weights = folder / "weights"
        final = weights / f"epoch_{actual}.pt"
        best = weights / "best_val_recall.pt"
        if not (_intact_checkpoint(final) and _intact_checkpoint(best)):
            return False
        final_hash = file_sha256(final)
        if final_hash != file_sha256(weights / "last.pt"):
            return False
        if not recall_patience:
            return True  # Published fixed-budget runs predate run_summary.json.
        summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            return False
        required_ints = {"schema_version": 1, "max_epochs": epochs, "epochs_completed": actual,
                         "recall_patience": recall_patience}
        if any(type(summary.get(key)) is not int or summary[key] != value
               for key, value in required_ints.items()):
            return False
        best_rank, best_epoch = (-1.0, -1.0), 0
        for row in rows:
            epoch = int(row["epoch"])
            rank = (float(row["val_recall"]), float(row["val_precision"]))
            if rank > best_rank:
                best_rank, best_epoch = rank, epoch
            # A later epoch cannot follow one that already exhausted patience.
            if epoch - best_epoch >= recall_patience and epoch != actual:
                return False
        reason = "epoch_limit" if actual == epochs else "patience"
        if actual < epochs and actual - best_epoch != recall_patience:
            return False
        return (
            type(summary.get("best_epoch")) is int and summary["best_epoch"] == best_epoch
            and summary.get("stop_reason") == reason
            and math.isclose(summary["best_recall"], best_rank[0], rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(summary["best_precision"], best_rank[1], rel_tol=1e-12, abs_tol=1e-12)
            and summary.get("history") == "epoch_curves.csv"
            and summary.get("checkpoint") == "weights/best_val_recall.pt"
            and summary.get("final_checkpoint") == f"weights/epoch_{actual}.pt"
            and summary.get("last_checkpoint") == "weights/last.pt"
            and summary.get("checkpoint_sha256") == file_sha256(best)
            and summary.get("final_checkpoint_sha256") == final_hash
        )
    except (OSError, ValueError, KeyError, TypeError, csv.Error, yaml.YAMLError):
        return False


def _release_training_memory():
    """Release unreachable models between training and evaluation jobs."""
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


@contextmanager
def _keep_system_awake():
    """Keep a Windows notebook queue awake without changing the power plan."""
    set_state = None
    if os.name == "nt":
        set_state = ctypes.windll.kernel32.SetThreadExecutionState
        set_state.argtypes = [ctypes.c_uint32]
        set_state.restype = ctypes.c_uint32
        if not set_state(0x80000001):
            raise OSError("Could not keep the system awake during training.")
    try:
        yield
    finally:
        if set_state is not None:
            set_state(0x80000000)


@_keep_system_awake()
def run_recipes(prepared, pipeline_versions, settings, train_model, *, on_completed=None, allow_training=True):
    """Return each recipe's completed run folder, training in order when necessary."""
    if not prepared:
        return {}
    recall_patience = settings.recall_patience
    if type(recall_patience) is not int or recall_patience < 0:
        raise ValueError("recall_patience must be a nonnegative integer.")
    common = dict(epochs=settings.epochs, batch=settings.batch_size, imgsz=settings.image_size, seed=settings.seed,
                  data=str(Path(settings.dataset).resolve()), model=str(Path(settings.stock_weights).resolve()),
                  single_cls=True, patience=0, val=True, save=True, workers=0)
    scoring = dict(confidence=settings.confidence, nms_iou=settings.nms_iou, image_size=settings.image_size)
    inputs = {key: file_sha256(common[key]) for key in ("model", "data")}
    inputs.update({split: split_sha256(settings.dataset, split) for split in ("train", "val")})

    root = Path(settings.runs).resolve() / "augmentations"
    exported = load_exported_runs(settings)
    completed = {}
    for label, augmentations in prepared.items():
        expected = {**common, **augmentations}
        signature = [expected, scoring, inputs, version("ultralytics")]
        if label in pipeline_versions:
            signature.append(pipeline_versions[label])
        if recall_patience:
            signature.append({"recall_patience": recall_patience, "stopping_policy": "validation_rank_v1"})
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
        slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40] or "recipe"
        stem = f"{slug}-{digest}"
        attempt_name = re.compile(rf"{re.escape(stem)}(?:-\d+)?")
        saved = next((run for run in exported if run["label"] == label
                      and run["manifest"].get("signature") == portable_signature(signature)), None)
        folder = saved["folder"] if saved is not None else None
        if folder is not None:
            print(f"Reusing exported {label}: {folder}")
        for attempt in sorted(root.glob(f"{stem}*")):
            if folder is not None:
                break
            if attempt_name.fullmatch(attempt.name) and completed_run(
                attempt, expected, scoring, recall_patience=recall_patience,
            ):
                folder = attempt
                print(f"Reusing {label}: {folder}")
                break
        if folder is None:
            if not allow_training:
                raise FileNotFoundError(
                    f"No completed {label} run matches the current data and settings. "
                    "Restore its exported checkpoints or explicitly enable new training."
                )
            new_run = train_model(f"augmentations/{stem}", settings.epochs, settings=settings,
                                  recall_patience=recall_patience, **augmentations)
            folder = Path(new_run).resolve()
            if folder.parent != root or not attempt_name.fullmatch(folder.name):
                raise RuntimeError(f"{label}: trainer returned an unexpected run directory: {folder}.")
            if not completed_run(folder, expected, scoring, recall_patience=recall_patience):
                raise RuntimeError(f"{label}: training did not produce a complete matching run in {root}.")
        folder = export_completed_run(label, folder, settings, signature=signature)
        completed[label] = folder
        _release_training_memory()
        if on_completed is not None:
            try:
                on_completed(label, folder)
            finally:
                _release_training_memory()
    return completed
