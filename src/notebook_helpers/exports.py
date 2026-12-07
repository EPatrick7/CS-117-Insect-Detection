"""Publish portable, verified experiment checkpoints outside the ignored runs folder."""

import csv
import hashlib
import json
import math
import shutil
import tempfile
import warnings
from pathlib import Path

import yaml

from .settings import REPO_ROOT


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def portable_signature(signature):
    """Compare inputs by their hashes instead of the machine's checkout location."""
    signature = json.loads(json.dumps(signature))
    for key in ("model", "data"):
        signature[0][key] = f"sha256:{signature[2][key]}"
    return signature


def _atomic_copy(source, destination, checksum):
    if destination.is_file() and _sha256(destination) == checksum:
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        shutil.copy2(source, staged)
        if _sha256(staged) != checksum:
            raise ValueError(f"Checkpoint or report changed while exporting {source}.")
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def _atomic_text(destination, text):
    if destination.is_file() and destination.read_text(encoding="utf-8") == text:
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, mode="w", encoding="utf-8", delete=False) as stream:
        staged = Path(stream.name)
        stream.write(text)
    try:
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)


def _member(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Run artifact is outside its folder: {name}")
    return path


def valid_epoch_measurements(rows):
    """Allow earlier NaN validation loss as a curve gap, but require valid final loss and scores."""
    metrics = ("tp", "fp", "fn", "recall", "precision", "mAP50")
    try:
        for row in rows:
            if not all(math.isfinite(float(row[f"{split}_{key}"]))
                       for split in ("train", "val") for key in metrics):
                return False
            if not math.isfinite(float(row["train_box_loss"])):
                return False
            if math.isinf(float(row["val_box_loss"])):
                return False
        return bool(rows) and math.isfinite(float(rows[-1]["val_box_loss"]))
    except (KeyError, TypeError, ValueError):
        return False


def _validate_history(folder, summary):
    with _member(folder, summary["history"]).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    count = summary["epochs_completed"]
    if [int(row["epoch"]) for row in rows] != list(range(1, count + 1)):
        raise ValueError(f"Incomplete epoch history in {folder}.")
    if not 1 <= count <= summary["max_epochs"] or (not summary["recall_patience"] and count != summary["max_epochs"]):
        raise ValueError(f"Incomplete training run in {folder}.")
    if not valid_epoch_measurements(rows):
        raise ValueError(f"Invalid epoch measurements in {folder}.")
    best = max(rows, key=lambda row: (float(row["val_recall"]), float(row["val_precision"]), -int(row["epoch"])))
    if (int(best["epoch"]) != summary["best_epoch"]
            or not math.isclose(float(best["val_recall"]), summary["best_recall"], rel_tol=1e-12)
            or not math.isclose(float(best["val_precision"]), summary["best_precision"], rel_tol=1e-12)):
        raise ValueError(f"Selected checkpoint disagrees with history in {folder}.")
    return rows


def _read_export(folder):
    manifest = json.loads((folder / "export_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(f"Unsupported export manifest in {folder}.")
    for name, checksum in manifest["files"].items():
        if Path(name).name != name or _sha256(_member(folder, name)) != checksum:
            raise ValueError(f"Export checksum mismatch for {folder / name}.")
    summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
    for field in ("checkpoint", "final_checkpoint"):
        if manifest["files"].get(summary[field]) != summary[f"{field}_sha256"]:
            raise ValueError(f"Export checkpoint metadata mismatch in {folder}.")
    if not {"run_summary.json", summary["history"]}.issubset(manifest["files"]):
        raise ValueError(f"Missing exported reports in {folder}.")
    _validate_history(folder, summary)
    return {"label": manifest["label"], "folder": folder, "summary": summary, "manifest": manifest}


def load_exported_runs(settings):
    """Return verified exports as label/folder/summary/manifest dictionaries."""
    root = Path(settings.trained).resolve() / "augmentations"
    exports = []
    for path in sorted(root.glob("*/export_manifest.json")):
        try:
            exports.append(_read_export(path.parent))
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            warnings.warn(f"Skipping invalid saved experiment: {error}", stacklevel=2)
    return exports


def export_completed_run(label, folder, settings, *, signature=None):
    """Copy completed weights and reports atomically; retain the original run as a backup.

    Supplying the queue signature enables automatic reuse after a fresh checkout.
    Exports without it can be inspected but are never assumed to match a new queue.
    """
    folder = Path(folder).resolve()
    destination = Path(settings.trained).resolve() / "augmentations" / folder.name
    if folder == destination:
        _read_export(folder)
        return folder
    summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
    _validate_history(folder, summary)
    source_summary = dict(summary)
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for field in ("checkpoint", "final_checkpoint"):
        source = _member(folder, source_summary[field])
        checksum = source_summary[f"{field}_sha256"]
        if _sha256(source) != checksum:
            raise ValueError(f"Source checkpoint checksum mismatch: {source}")
        summary[field] = source.name
        _atomic_copy(source, destination / source.name, checksum)
        files[source.name] = checksum
    summary["last_checkpoint"] = summary["final_checkpoint"]
    for name in ("epoch_curves.csv", "results.csv"):
        source = folder / name
        if source.is_file():
            files[name] = _sha256(source)
            _atomic_copy(source, destination / name, files[name])
    args_path = folder / "args.yaml"
    if args_path.is_file():
        args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
        repo = REPO_ROOT
        for key in ("model", "data", "project", "save_dir"):
            if args.get(key) and Path(args[key]).is_absolute():
                path = Path(args[key]).resolve()
                if path.is_relative_to(repo):
                    args[key] = path.relative_to(repo).as_posix()
        _atomic_text(destination / "args.yaml", yaml.safe_dump(args, sort_keys=False))
        files["args.yaml"] = _sha256(destination / "args.yaml")
    _atomic_text(destination / "run_summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    files["run_summary.json"] = _sha256(destination / "run_summary.json")
    manifest = {"schema_version": 1, "label": label, "run_name": folder.name,
                "signature": portable_signature(signature) if signature is not None else None, "files": files}
    old_manifest = destination / "export_manifest.json"
    if signature is None and old_manifest.is_file():
        old = json.loads(old_manifest.read_text(encoding="utf-8"))
        if old.get("files") == files and old.get("label") == label:
            manifest["signature"] = old.get("signature")
    # Publishing the manifest last prevents partial exports from being reused.
    _atomic_text(old_manifest, json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    _read_export(destination)
    return destination
