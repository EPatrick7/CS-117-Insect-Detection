"""Draw notebook 03's historical training and validation figures from saved measurements."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import display

from .evaluation import comparison_scores


SPLIT_COLORS = {"train": "#2464A2", "val": "#C45219", "test": "#087C68"}
SPLIT_LABELS = {"train": "Train", "val": "Validation", "test": "Test"}
MODEL_LABELS = {
    "Stock baseline": "Stock (insect prompt)",
    "3 Epoch Checkin Model": "Three-epoch check-in",
    "100 Epoch Training": "100 epochs, mosaic off",
    "100 Epoch + Mosaic Augments)": "100 epochs, mosaic on",
}


def plot_pair(ax, history, metric):
    """Draw train and validation values on the same axes, with percentages for recall and precision."""
    epoch = history["epoch"].to_numpy()
    end = epoch[-1]
    for split in ("train", "val"):
        values = history[f"{split}_{metric}"].to_numpy()
        if metric == "precision":
            predictions = history[f"{split}_tp"].to_numpy() + history[f"{split}_fp"].to_numpy()
            values = np.where(predictions > 0, values, np.nan)
        if metric in ("recall", "precision"):
            values = 100 * values
        color = SPLIT_COLORS[split]
        ax.plot(epoch, values, color=color, marker="." if len(epoch) <= 10 else None,
                linewidth=1.8, label=SPLIT_LABELS[split])
    ax.set_xticks(np.linspace(1, end, min(end, 6), dtype=int))
    ax.set_xlim(0.75, end + 0.25)
    ax.set_xlabel("Epoch")
    ax.grid(axis="y", alpha=0.2)


def plot_checkin(history, results):
    """Show the measured scores at epoch 3 and the loss recorded at each epoch."""
    if history is None:
        print("Skipping the check-in history plot: its saved measurements are unavailable.")
        return
    final = history.row(-1, named=True)
    fig, (scores, loss) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle("Three-epoch check-in", fontsize=15, weight="bold")

    # Each metric gets a group of bars. The number above each bar is its measured value.
    metric_positions = np.array([0, 1])
    splits = ("train", "test")
    width = 0.33
    for i, split in enumerate(splits):
        percent = [100 * final[f"{split}_recall"], 100 * final[f"{split}_precision"]]
        offset = (i - (len(splits) - 1) / 2) * width
        bars = scores.bar(metric_positions + offset, percent, width, color=SPLIT_COLORS[split], label=SPLIT_LABELS[split])
        labels = [f"{value:.2f}%" for value in percent]
        if final[f"{split}_tp"] + final[f"{split}_fp"] == 0:
            labels[1] = "No boxes"
        scores.bar_label(bars, labels=labels, padding=3)
    scores.set_xticks(metric_positions, ["Recall", "Precision"])
    scores.set(title="Train and test scores at epoch 3", ylabel="Percent", ylim=(0, 110), yticks=range(0, 101, 20))
    scores.set_axisbelow(True)
    scores.grid(axis="y", alpha=0.2)
    scores.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=len(splits), frameon=False)

    plot_pair(loss, history, "box_loss")
    loss.set(title="Training and validation box loss", ylabel="Box loss (CIoU)")
    loss.legend(frameon=False)
    fig.savefig(results / "checkin_curves.png", dpi=160)
    plt.show()


def plot_model_history(name, history, filename, results):
    """Plot recall, precision, and box loss for one training run."""
    if history is None:
        print(f"Skipping the history plot for {name}: its per-epoch measurements are unavailable.")
        return
    fig, (recall, precision, loss) = plt.subplots(1, 3, figsize=(12, 3.3), layout="constrained")
    plot_pair(recall, history, "recall")
    plot_pair(precision, history, "precision")
    plot_pair(loss, history, "box_loss")
    recall.set(title=f"{name}\nRecall", ylabel="Recall (%)", ylim=(-2, 102))
    precision.set(title="Precision", ylabel="Precision (%)", ylim=(-2, 102))
    loss.set(title="Box loss", ylabel="Box loss (CIoU)")
    recall.legend(frameon=False)
    fig.savefig(results / filename, dpi=160)
    plt.show()


def plot_training_curves(checkin_history, plain_history, mosaic_history, prompt_recall, end_epoch, results):
    """Compare the prompt-averaged baseline, the three-epoch check-in, and the two longer runs."""
    if plain_history is None and mosaic_history is None:
        print("Skipping the training-epoch plot: neither 100-epoch run has saved per-epoch measurements.")
        return
    validation_folder = results / "val"
    validation_folder.mkdir(parents=True, exist_ok=True)

    navy, muted = "#192344", "#475772"
    purple, plain, mosaic = "#70439A", "#AA490F", "#007B80"
    fig, ax = plt.subplots(figsize=(12.48, 6.63))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.79, bottom=0.15)
    fig.text(0.085, 0.91, "Validation recall by training epoch",
             fontsize=24, fontweight="bold", color=navy)

    # Use the same evaluation metadata as the results table, including for rechecks.
    summary = validation_folder / "comparison.csv"
    if summary.is_file():
        score = pl.read_csv(summary).row(0, named=True)
        insects = score["tp"] + score["fn"]
        fig.text(0.085, 0.85,
                 f"{score['images']} validation photos   /   {insects} labeled insects   /   "
                 f"Confidence cutoff {score['confidence']:g}",
                 fontsize=13, color=muted)

    line_style = (0, (5, 4))
    if checkin_history is not None:
        checkin = checkin_history.drop_nulls("val_recall").sort("epoch").row(-1, named=True)
        checkin_epoch = checkin["epoch"]
        checkin_percent = 100 * checkin["val_recall"]
        ax.hlines(checkin_percent, checkin_epoch, end_epoch, colors=purple,
                  linewidth=1.4, linestyles=line_style)
        ax.scatter(checkin_epoch, checkin_percent, s=72, marker="D", color=purple,
                   edgecolor="white", linewidth=1.2, zorder=4)
        ax.annotate(f"{checkin_epoch}-epoch check-in   {checkin_percent:.1f}%",
                    (checkin_epoch, checkin_percent), (0.085, 0.86),
                    textcoords="axes fraction", color=purple, weight="bold", fontsize=13,
                    arrowprops=dict(arrowstyle="-", color=purple),
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    for label, history, color, label_position in (
        ("Mosaic off", plain_history, plain, (0.59, 0.59)),
        ("Mosaic on", mosaic_history, mosaic, (0.47, 0.92)),
    ):
        if history is None:
            continue
        measured = history.drop_nulls("val_recall").sort("epoch")
        ax.plot(measured["epoch"], 100 * measured["val_recall"], color=color, linewidth=2)
        # The training loop breaks peak-recall ties using validation precision.
        peak = measured.sort(["val_recall", "val_precision", "epoch"],
                             descending=[True, True, False]).row(0, named=True)
        epoch = peak["epoch"]
        percent = 100 * peak["val_recall"]
        ax.scatter(epoch, percent, s=52, marker="D", color=color,
                   edgecolor="white", linewidth=1.1, zorder=4)
        ax.annotate(f"{label}   {percent:.1f}% at epoch {epoch}", (epoch, percent),
                    label_position, textcoords="axes fraction", color=color,
                    weight="bold", fontsize=13, arrowprops=dict(arrowstyle="-", color=color),
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    if prompt_recall is not None:
        stock_percent = 100 * prompt_recall
        ax.hlines(stock_percent, 0, end_epoch, colors=muted, linewidth=1.4,
                  linestyles=line_style)
        ax.scatter(0, stock_percent, s=42, marker="s", color=muted, zorder=3)
        ax.annotate(f"Stock, 13-prompt mean   {stock_percent:.2f}%",
                    (0, stock_percent), (8, 4), textcoords="offset points",
                    fontsize=12, color=muted)

    ax.set(xlim=(-0.015 * end_epoch, 1.01 * end_epoch), ylim=(-2, 104),
           yticks=range(0, 101, 20), xlabel="Training epoch", ylabel="Validation recall")
    ax.set_xticks(np.linspace(0, end_epoch, min(end_epoch + 1, 11), dtype=int))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5EA")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#AEC0CF")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(colors=muted, labelsize=11)
    ax.xaxis.label.set(color=navy, fontsize=14)
    ax.yaxis.label.set(color=navy, fontsize=14)
    fig.savefig(results / "training_curves.png", dpi=200, facecolor="white")
    plt.show()


def show_scores(table):
    """Display counts, recall, precision, and average precision at the comparison cutoff."""
    cutoff = table["confidence"][0]
    scores = comparison_scores(table).with_columns(pl.col("model").replace(MODEL_LABELS)).select(
        "model", "epoch", "images", "tp", "fp", "fn",
        (100 * pl.col("recall")).round(2).alias("Recall (%)"),
        (100 * pl.col("precision")).round(2).alias("Precision (%)"),
        pl.col("mAP50_checkin").round(4).alias(f"mAP@50 (0–1, conf ≥ {cutoff:g})"),
    )
    with pl.Config(tbl_cols=-1):
        display(scores)


def plot_against_confidence(curves, table, metric, folder):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for model in table.iter_rows(named=True):
        name = model["model"]
        points = curves.filter(pl.col("model") == name)
        label = "Stock (insect prompt)" if model["epoch"] == 0 else MODEL_LABELS.get(name, name)
        line = ax.plot(points["confidence"], 100 * points[metric], label=label)[0]
        # The dot shows the score we measured at the check-in confidence cutoff.
        if metric == "recall" or model["tp"] + model["fp"] > 0:
            ax.scatter(model["confidence"], 100 * model[metric], color=line.get_color(), zorder=3)

    cutoff = table["confidence"][0]
    ax.axvline(cutoff, color="0.4", linestyle="--", label=f"Check-in cutoff ({cutoff:g})")
    ax.set(title=f"Validation {metric} vs. confidence at IoU 0.50",
           xlabel="Confidence cutoff", ylabel=f"{metric.capitalize()} (%)",
           xlim=(0, 1), ylim=(-2, 102), xticks=[0, 0.25, 0.5, 0.75, 1])
    ax.legend()
    fig.savefig(folder / f"{metric}_vs_confidence.png", dpi=170)
    plt.show()


def plot_validation_recall(scores, folder):
    """Plot the original validation comparison and the stock prompt mean."""
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    labels, values, annotations = [], [], []
    for row in scores.iter_rows(named=True):
        name, epoch = row["model"], row["epoch"]
        lower_name = name.lower()
        if epoch == 0:
            label = "Stock YOLO-World\n13-prompt mean"
        elif "check" in lower_name or name == "Three epochs":
            label = f"{epoch} epochs\nCheck-in"
        elif "mosaic" in lower_name or "training" in lower_name:
            mosaic = "on" if "mosaic" in lower_name and "off" not in lower_name else "off"
            label = f"{epoch} epochs\nMosaic {mosaic}"
        else:
            label = name

        recall = row["recall"]
        labels.append(label)
        values.append(100 * recall if recall is not None else np.nan)
        if recall is None:
            annotations.append("Unavailable")
        elif epoch == 0:
            annotations.append(f"{recall:.2%}")
        else:
            annotations.append(f"{recall:.1%}\n{row['tp']}/{row['tp'] + row['fn']}")

    bars = ax.bar(range(len(labels)), values, width=0.60,
                  color=["#627387" if epoch == 0 else "#2075A3" for epoch in scores["epoch"]])
    for bar, value, label in zip(bars, values, annotations):
        height = value if np.isfinite(value) else 0
        ax.annotate(label, (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=14, color="#142C45", linespacing=1.1)

    cutoff = scores["confidence"][0]
    ax.set_title("Validation recall before and after fine-tuning", loc="left",
                 fontsize=21, weight="bold", pad=31, color="#18294A")
    ax.text(0, 1.02, f"{scores['images'][0]} validation photos   ·   Confidence ≥ {cutoff:g}   ·   Match IoU ≥ 0.50",
            transform=ax.transAxes, fontsize=13, color="#435469", va="bottom")
    ax.set_ylabel("Labeled insects found", fontsize=15)
    ax.set_xticks(range(len(labels)), labels, fontsize=14)
    ax.set_yticks(range(0, 101, 20), [f"{p}%" for p in range(0, 101, 20)], fontsize=13)
    ax.set_ylim(0, 110)
    ax.tick_params(length=0, pad=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#77889A")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5EA")
    fig.savefig(folder / "recall.png", dpi=210)
    plt.show()


def plot_validation(table, folder):
    """Draw the four validation figures using the comparison table and its saved curves."""
    plot_validation_recall(comparison_scores(table), folder)

    curves = pl.read_csv(folder / "precision_recall.csv", schema_overrides={"recall": pl.Float64, "precision": pl.Float64})
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for model in table.iter_rows(named=True):
        name = model["model"]
        curve = curves.filter(pl.col("model") == name)
        label = "Stock (insect prompt)" if model["epoch"] == 0 else MODEL_LABELS.get(name, name)
        if not len(curve):
            label += " (no matches)"
        line = ax.plot(100 * curve["recall"], 100 * curve["precision"], label=label)[0]
        if model["precision"] is not None:
            ax.scatter(100 * model["recall"], 100 * model["precision"], color=line.get_color(), zorder=3)
    ax.set(title="Validation precision vs. recall at IoU 0.50", xlabel="Recall (%)", ylabel="Precision (%)",
           xlim=(-1, 101), ylim=(-2, 102))
    ax.legend()
    fig.savefig(folder / "precision_recall.png", dpi=170)
    plt.show()

    confidence_curves = pl.read_csv(folder / "confidence_curves.csv")
    plot_against_confidence(confidence_curves, table, "precision", folder)
    plot_against_confidence(confidence_curves, table, "recall", folder)
