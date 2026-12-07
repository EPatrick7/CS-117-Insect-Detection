"""Score insect detections and save the experiment's comparison tables."""

import math
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from ultralytics import YOLOWorld

from .runs import file_sha256, split_sha256
from .settings import PUBLISHED_CONTROL_EPOCHS


MATCH_IOU = 0.50  # The first IoU threshold in Ultralytics' per-image counts.
EVALUATION_BATCH = 8
STOCK_PROMPTS = {
    "insect", "bug", "beetle", "pest", "caterpillar", "larva", "stink bug",
    "grasshopper", "aphid", "soybean pest", "insect on a leaf", "animal", "object",
}
PROMPT_SWEEP = Path(__file__).resolve().parents[2] / "results/prompt_sweep/stock_prompt_sweep.csv"


def evaluate(model, split, cutoff, folder, settings):
    """Evaluate the original photos at one confidence cutoff with all species merged."""
    return model.val(
        data=str(settings.dataset), split=split, single_cls=True, augment=False,
        conf=cutoff, iou=settings.nms_iou, imgsz=settings.image_size,
        batch=EVALUATION_BATCH, workers=0, plots=False, verbose=False, save_txt=False,
        project=str(folder.parent.resolve()), name=folder.name, exist_ok=True,
    )


def count_insects(metrics):
    """Aggregate one-to-one matches at IoU 0.50 before calculating recall and precision."""
    images = metrics.box.image_metrics.values()
    tp = sum(image["tp"] for image in images)
    fp = sum(image["fp"] for image in images)
    fn = sum(image["fn"] for image in images)
    return {
        "tp": tp, "fp": fp, "fn": fn, "recall": tp / max(tp + fn, 1),
        "precision": tp / max(tp + fp, 1), "mAP50": float(metrics.box.map50),
    }


def _per_photo_counts(metrics):
    return pl.DataFrame([
        {"photo": photo, "tp": counts["tp"], "fp": counts["fp"], "fn": counts["fn"]}
        for photo, counts in metrics.box.image_metrics.items()
    ])


def _write_csv(table, path):
    """Replace the previous CSV only after all new rows have been written."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".csv", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        table.write_csv(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _confidence_curve(name, metrics, floor):
    precision = metrics.box.p_curve[0].copy()
    recall = metrics.box.r_curve[0]
    # Ultralytics assigns precision=1 above the highest prediction confidence.
    precision[(precision == 1) & (recall == 0)] = np.nan
    if not any(row["tp"] + row["fp"] for row in metrics.box.image_metrics.values()):
        precision[:] = np.nan
    return pl.DataFrame({
        "model": name, "confidence": metrics.box.px, "precision": precision, "recall": recall,
    }).filter(pl.col("confidence") >= floor)


def _precision_recall_curve(name, metrics):
    recall, precision, _, _ = metrics.box.curves_results[0]
    curve = pl.DataFrame({"model": name, "recall": recall, "precision": precision[0]})
    reached = count_insects(metrics)["recall"]
    if reached == 0:
        return curve.head(0)
    # Remove the display curve's padding beyond the model's measured recall.
    return curve.filter((pl.col("recall") <= reached) & (pl.col("precision") > 0))


def compare_models(models, split, folder, settings):
    """Write fixed-cutoff scores and per-photo counts, plus validation curves."""
    folder.mkdir(parents=True, exist_ok=True)
    rows, pr_curves, confidence_curves = [], [], []
    floor = settings.min_confidence_for_curves
    for name, epoch, weights in models:
        model = YOLOWorld(str(weights))
        work = folder / name
        work.mkdir(parents=True, exist_ok=True)
        fixed = evaluate(model, split, settings.confidence, work / "counts", settings)
        _write_csv(_per_photo_counts(fixed), work / "per_photo.csv")
        score = count_insects(fixed)
        if score["tp"] + score["fp"] == 0:
            score["precision"] = None

        full_curve = evaluate(model, split, floor, work / "pr", settings)
        score.update(
            model=name, epoch=epoch, split=split, images=len(fixed.box.image_metrics),
            confidence=settings.confidence, match_iou=MATCH_IOU, nms_iou=settings.nms_iou,
            image_size=settings.image_size, checkpoint=str(weights), ap_floor=floor,
            mAP50_full_curve=float(full_curve.box.map50),
        )
        rows.append(score)
        if split == "val":
            pr_curves.append(_precision_recall_curve(name, full_curve))
            confidence_curves.append(_confidence_curve(name, full_curve, floor))

    table = pl.DataFrame(rows).rename({"mAP50": "mAP50_checkin"})
    _write_csv(table, folder / "comparison.csv")
    if pr_curves:
        _write_csv(pl.concat(pr_curves), folder / "precision_recall.csv")
        _write_csv(pl.concat(confidence_curves), folder / "confidence_curves.csv")
    return table


def stock_prompt_recall(stock):
    """Return the unweighted validation mean of the 13 presentation prompts."""
    rows = pl.read_csv(PROMPT_SWEEP).filter(
        pl.col("prompt").is_in(STOCK_PROMPTS), pl.col("conf") == stock["confidence"],
    )
    same_photos = (pl.col("images") == stock["images"]) & (
        pl.col("matches") + pl.col("misses") == stock["tp"] + stock["fn"]
    )
    if (stock["split"] != "val" or stock["image_size"] != 640 or stock["nms_iou"] != 0.45
            or stock["match_iou"] != MATCH_IOU or rows.height != len(STOCK_PROMPTS)
            or set(rows["prompt"]) != STOCK_PROMPTS or not rows.select(same_photos.all()).item()):
        warnings.warn("No matching 13-prompt validation sweep for these scoring settings.", stacklevel=2)
        return None
    return rows["recall"].mean()


def comparison_scores(table):
    """Use the 13-prompt mean in the presentation's validation summary."""
    rows = table.to_dicts()
    for row in rows:
        if row["epoch"] == 0 and row["split"] == "val":
            mean_recall = stock_prompt_recall(row)
            row.update(
                model="Stock (13-prompt mean)", recall=mean_recall, tp=None, fp=None, fn=None,
                precision=None, mAP50_checkin=None, mAP50_full_curve=None,
            )
    return pl.DataFrame(rows, schema=table.schema)


def best_epoch(name, history, weights):
    """Prefer higher validation recall, then precision, then the earlier epoch."""
    ranked = history.drop_nulls("val_recall").sort(
        ["val_recall", "val_precision", "epoch"], descending=[True, True, False], nulls_last=True,
    )
    row = ranked.row(0, named=True)
    return {
        "model": name, "epoch": row["epoch"], "recall": row["val_recall"],
        "precision": row["val_precision"] if row["val_tp"] + row["val_fp"] else None,
        "checkpoint": str(weights),
    }


def save_validation_by_epoch(validation, checkin_history, comparison_runs, folder):
    """Save the measured epoch histories with the stock and three-epoch references."""
    stock = validation.filter(pl.col("model") == "Stock baseline").row(0, named=True)
    insects = stock["tp"] + stock["fn"]
    metrics = ["val_tp", "val_fp", "val_fn", "val_recall", "val_precision"]
    stock_row = dict.fromkeys(metrics)
    stock_row["val_recall"] = stock_prompt_recall(stock)
    rows = [{"model": "Stock (13-prompt mean)", "epoch": 0, **stock_row}]
    if checkin_history is None:
        checkin = validation.filter(
            pl.col("epoch") == 3, pl.col("model").is_in(["3 Epoch Checkin Model", "Three epochs", "Check-in"]),
        ).select([pl.col(key.removeprefix("val_")).alias(key) for key in metrics])
    else:
        checkin = checkin_history.filter(pl.col("epoch") == 3).select(metrics)
    if not checkin.is_empty():
        rows.append({"model": "Check-in", "epoch": 3, **checkin.row(0, named=True)})
    for label, history, _ in comparison_runs:
        if history is None:
            continue
        if (history["val_tp"] + history["val_fn"]).unique().to_list() != [insects]:
            raise ValueError(f"Validation insect count differs for {label}.")
        rows.extend({"model": label, **row} for row in history.select("epoch", *metrics).to_dicts())
    table = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        split=pl.lit("val"), images=pl.lit(stock["images"]), labeled_insects=pl.lit(insects),
        confidence=pl.lit(stock["confidence"]), match_iou=pl.lit(stock["match_iou"]),
        nms_iou=pl.lit(stock["nms_iou"]), image_size=pl.lit(stock["image_size"]),
    )
    folder.mkdir(parents=True, exist_ok=True)
    _write_csv(table, folder / "validation_by_epoch.csv")
    return table


def _cached_test_rows(paths):
    # A damaged cell becomes null without changing the types of intact rows.
    types = {
        **dict.fromkeys(("images", "tp", "fp", "fn", "batch", "image_size"), pl.Int64),
        **dict.fromkeys(("recall", "confidence", "match_iou", "nms_iou"), pl.Float64),
        **dict.fromkeys(("single_cls", "augment"), pl.Boolean),
        **dict.fromkeys(("ultralytics_version", "checkpoint_sha256", "test_sha256"), pl.String),
    }
    rows = []
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        try:
            table = pl.read_csv(path, schema_overrides=types, ignore_errors=True, truncate_ragged_lines=True)
        except (pl.exceptions.PolarsError, UnicodeError):
            continue
        for row in table.iter_rows(named=True):
            counts = [row.get(field) for field in ("images", "tp", "fp", "fn")]
            if any(count is None or count < 0 for count in counts):
                continue
            images, tp, _, fn = counts
            recall = row.get("recall")
            if images and recall is not None and math.isclose(recall, tp / max(tp + fn, 1)):
                rows.append(row)
    return rows


def _measure_test_rows(selected, rows, partial, settings):
    """Checkpoint each new score so a later model failure can be resumed."""
    for row in selected:
        model = YOLOWorld(row["checkpoint"])
        metrics = evaluate(model, "test", settings.confidence, partial.parent / "evaluation", settings)
        if not metrics.box.image_metrics:
            raise ValueError(f"No test images were scored for {row['model']}.")
        counts = count_insects(metrics)
        row.update(images=len(metrics.box.image_metrics),
                   **{field: counts[field] for field in ("tp", "fp", "fn", "recall")})
        print(f"Measured test recall for {row['model']}.")
        _write_csv(pl.DataFrame([r for r in rows if "recall" in r]), partial)


def save_test_counts(comparison_runs, folder, settings, *, selected_epochs=None, include_checkin=True, force=False):
    """Score supplied checkpoints; force=True reruns inference instead of reusing cached counts."""
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "test_counts.csv"
    partial = folder / "test_counts.partial.csv"
    cached = [] if force else _cached_test_rows(
        [partial, output, settings.results / "reference_comparison/test_counts.csv"]
    )
    protocol = dict(
        split="test", confidence=settings.confidence, match_iou=MATCH_IOU, nms_iou=settings.nms_iou,
        image_size=settings.image_size, batch=EVALUATION_BATCH, single_cls=True, augment=False,
        ultralytics_version=version("ultralytics"), test_sha256=split_sha256(settings.dataset, "test"),
    )
    models = [("Check-in", 3, 3, settings.trained / "checkin_epoch_3.pt")] if include_checkin else []
    for label, history, weights in comparison_runs:
        if history is None:
            if Path(weights).name not in {
                f"plain_epoch_{PUBLISHED_CONTROL_EPOCHS}.pt",
                f"mosaic_epoch_{PUBLISHED_CONTROL_EPOCHS}.pt",
            }:
                raise ValueError(f"Cannot determine the final epoch for {label} without its training history.")
            stopped_epoch = PUBLISHED_CONTROL_EPOCHS
        else:
            if history.is_empty():
                raise ValueError(f"Cannot determine the stopped epoch for {label} from an empty history.")
            stopped_epoch = int(history["epoch"][-1])
        epoch = stopped_epoch
        if selected_epochs is not None:
            if label not in selected_epochs:
                raise ValueError(f"Missing validation-selected epoch for {label}.")
            epoch = selected_epochs[label]
            if type(epoch) is not int or not 1 <= epoch <= stopped_epoch:
                raise ValueError(f"Invalid validation-selected epoch for {label}: {epoch}.")
            if history is None or epoch not in history["epoch"].to_list():
                raise ValueError(f"The selected epoch for {label} must have validation history.")
        models.append((label, epoch, stopped_epoch, weights))
    rows = []
    reused, missing = [], []
    for label, epoch, stopped_epoch, weights in models:
        key = {**protocol, "checkpoint_sha256": file_sha256(weights)}
        row = dict(model=label, epoch=epoch, checkpoint=str(weights), **key)
        if selected_epochs is not None:
            row["stopped_epoch"] = stopped_epoch
        previous = next((r for r in cached if all(r.get(k) == v for k, v in key.items())), None)
        if previous is None:
            missing.append(row)
        else:
            row.update({k: previous[k] for k in ("images", "tp", "fp", "fn", "recall")})
            reused.append(row)
        rows.append(row)
    _measure_test_rows(missing, rows, partial, settings)
    samples = {(r["images"], r["tp"] + r["fn"]) for r in rows}
    if len(samples) > 1:
        # Individually plausible cached counts can still disagree about the test split.
        _measure_test_rows(reused, rows, partial, settings)
    else:
        for row in reused:
            print(f"Reused measured test recall for {row['model']}.")
    table = pl.DataFrame(rows)
    if table["images"].n_unique() != 1 or (table["tp"] + table["fn"]).n_unique() != 1:
        raise ValueError("The models were scored on different test samples.")
    _write_csv(table, output)
    partial.unlink(missing_ok=True)
    return table
