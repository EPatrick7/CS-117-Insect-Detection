"""Grid search over learning rate, weight decay, and momentum.

Eric: this calls the notebook 03 trainer, train_model in
src/notebook_helpers/training.py. Each trial starts from
models/yolov8s-worldv2.pt, reads insect12c.yaml, and trains every pest
species as the one class "insect".

What changes
    LEARNING_RATES, WEIGHT_DECAYS, and MOMENTUMS below are crossed, so the
    default lists are 3 x 2 x 2 = 12 trials. The first trial is the optimizer
    from the published mosaic run: learning rate 0.01, weight decay 0.0005,
    momentum 0.937. Edit those three tuples to change the search.

What stays fixed
    Mosaic stays on (MOSAIC = 1.0), with Ultralytics' default color, shift,
    zoom, and horizontal flip. Image size is 640, batch size is 4, and the
    seed is 0, matching notebook 03.
    Early stopping is off. recall_patience is 0, and the trainer also passes
    patience=0 to Ultralytics, so each trial runs every epoch you ask for.
    The default is 100 epochs, the same budget as the published runs.

How a checkpoint is picked
    After each epoch the trainer scores validation at confidence 0.25 and
    NMS IoU 0.45. A predicted box counts as a find when it overlaps a labeled
    insect at IoU 0.50. The kept weights are the epoch with the highest
    validation recall. Higher precision wins a tie, then the earlier epoch.
    The test split is left untouched. Score the winning checkpoint there
    only after the search is done.

How to run it
    From the repository root, in the environment that has requirements.txt:

        python src/gridsearch_will.py --dry-run
        python src/gridsearch_will.py

    --dry-run prints the 12 trials and a time estimate, then exits.
    One 100-epoch run took about 98 minutes on the project laptop, so this
    grid is about 20 hours. Add --epochs 50 to cut that roughly in half, and
    retrain the best row for 100 epochs before comparing it with the
    published models. Add --batch 2 if the machine runs out of memory.
    The published comparison used batch 4.

    Ctrl-C is safe. Run the same command again and any trial that already
    has a finished run_summary.json is skipped. A trial that errors is
    written on the leaderboard and the next one starts. A half-finished
    folder is renamed to *_stopped_<time> so the retry starts clean.

Where the output goes
    results/grid_search/leaderboard.csv is rewritten after every trial,
    best validation score first. Weights, args.yaml, and epoch_curves.csv
    for each trial are under runs/grid_search/. The checkpoint column points
    at that trial's weights/best_val_recall.pt.
"""

import argparse
import csv
import json
import os
import sys
import traceback
from datetime import datetime
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Every combination is one run. The published mosaic model used the middle
# learning rate, the smaller weight decay, and momentum 0.937.
LEARNING_RATES = (0.001, 0.01, 0.02)
WEIGHT_DECAYS = (0.0005, 0.005)
MOMENTUMS = (0.9, 0.937)
MOSAIC = 1.0

# README timing for one 100-epoch run on the project laptop.
MINUTES_PER_100_EPOCHS = 98

LEADERBOARD_FIELDS = (
    "trial", "lr0", "weight_decay", "momentum", "mosaic", "batch", "epochs",
    "best_epoch", "val_recall", "val_precision", "checkpoint", "folder", "error",
)


def _num(value):
    return format(value, ".6g")


def grid():
    """List trials with the published optimizer setting first."""
    published = (0.01, 0.0005, 0.937)
    trials = []
    for lr0, weight_decay, momentum in product(LEARNING_RATES, WEIGHT_DECAYS, MOMENTUMS):
        name = f"e{{epochs}}_b{{batch}}_lr{_num(lr0)}_wd{_num(weight_decay)}_mom{_num(momentum)}"
        trials.append({
            "lr0": lr0,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "mosaic": MOSAIC,
            "name_template": name,
            "published": (lr0, weight_decay, momentum) == published,
        })
    trials.sort(key=lambda trial: (not trial["published"], trial["lr0"], trial["weight_decay"], trial["momentum"]))
    return trials


def run_name(trial, epochs, batch):
    return trial["name_template"].format(epochs=epochs, batch=batch)


def expected_args(trial, settings):
    return {
        "epochs": settings.epochs,
        "batch": settings.batch_size,
        "imgsz": settings.image_size,
        "seed": settings.seed,
        "mosaic": trial["mosaic"],
        "lr0": trial["lr0"],
        "weight_decay": trial["weight_decay"],
        "momentum": trial["momentum"],
        "single_cls": True,
    }


def _close(got, expected):
    if isinstance(expected, float):
        try:
            return abs(float(got) - expected) <= 1e-8
        except (TypeError, ValueError):
            return False
    return got == expected


def completed_summary(folder, expected, epochs):
    """Return the run summary when this folder is a finished trial of this exact setup."""
    summary_path = folder / "run_summary.json"
    args_path = folder / "args.yaml"
    if not summary_path.is_file() or not args_path.is_file():
        return None
    import yaml
    args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    if any(not _close(args.get(key), value) for key, value in expected.items()):
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("max_epochs") != epochs or summary.get("epochs_completed") != epochs:
        return None
    if summary.get("stop_reason") != "epoch_limit":
        return None
    return summary


def park_unfinished(folder):
    """Move a partial run aside so a restarted trial gets a clean folder."""
    if not folder.exists():
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parked = folder.with_name(f"{folder.name}_stopped_{stamp}")
    folder.rename(parked)
    print(f"Moved unfinished run aside: {parked}", flush=True)


def leaderboard_row(trial, settings, folder, summary, error=""):
    return {
        "trial": run_name(trial, settings.epochs, settings.batch_size),
        "lr0": _num(trial["lr0"]),
        "weight_decay": _num(trial["weight_decay"]),
        "momentum": _num(trial["momentum"]),
        "mosaic": _num(trial["mosaic"]),
        "batch": str(settings.batch_size),
        "epochs": str(settings.epochs),
        "best_epoch": "" if summary is None else str(summary["best_epoch"]),
        "val_recall": "" if summary is None else f"{summary['best_recall']:.6f}",
        "val_precision": "" if summary is None else f"{summary['best_precision']:.6f}",
        "checkpoint": "" if summary is None else str(folder / summary["checkpoint"]),
        "folder": "" if folder is None else str(folder),
        "error": error,
    }


def write_leaderboard(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: (
        row["error"] != "",
        -(float(row["val_recall"]) if row["val_recall"] else -1.0),
        -(float(row["val_precision"]) if row["val_precision"] else -1.0),
        int(row["best_epoch"]) if row["best_epoch"] else 10**9,
        row["trial"],
    ))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LEADERBOARD_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    temporary.replace(path)
    return ordered


def print_leaderboard(rows):
    finished = [row for row in rows if not row["error"]]
    if not finished:
        print("No trial finished.", flush=True)
        return
    best = finished[0]
    print("\nValidation leaderboard (recall, then precision, then earlier epoch):", flush=True)
    print(f"{'recall':>8} {'precision':>10} {'epoch':>6}  trial", flush=True)
    for row in finished:
        print(f"{float(row['val_recall']):8.3f} {float(row['val_precision']):10.3f} "
              f"{int(row['best_epoch']):6d}  {row['trial']}", flush=True)
    print(f"\nBest validation trial: {best['trial']}", flush=True)
    print(f"Checkpoint: {best['checkpoint']}", flush=True)
    print("This ranking uses validation only. Score the winner on the test split after the search.", flush=True)


def estimate_hours(trials, epochs):
    minutes = len(trials) * epochs / 100 * MINUTES_PER_100_EPOCHS
    return minutes / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=100, help="epochs per trial (default 100, same as notebook 03)")
    parser.add_argument("--batch", type=int, default=4, help="lower this if the run runs out of memory")
    parser.add_argument("--dry-run", action="store_true", help="print the grid and exit without training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        raise SystemExit("--epochs and --batch must be positive.")

    os.chdir(ROOT)
    trials = grid()
    hours = estimate_hours(trials, args.epochs)
    print(f"{len(trials)} trials x {args.epochs} epochs, batch {args.batch}, mosaic {MOSAIC}.", flush=True)
    print(f"Project-laptop estimate: about {hours:.1f} hours "
          f"({MINUTES_PER_100_EPOCHS} minutes per 100-epoch run).", flush=True)
    print("Validation only. The test split is not scored.", flush=True)
    for index, trial in enumerate(trials, start=1):
        mark = " (published defaults)" if trial["published"] else ""
        print(f"  {index:2d}. lr0={_num(trial['lr0'])}  weight_decay={_num(trial['weight_decay'])}  "
              f"momentum={_num(trial['momentum'])}{mark}", flush=True)
    if args.dry_run:
        return

    from src.notebook_helpers.settings import ExperimentSettings
    from src.notebook_helpers.training import train_model

    settings = ExperimentSettings(
        epochs=args.epochs,
        batch_size=args.batch,
        recall_patience=0,
        stock_weights=ROOT / "models/yolov8s-worldv2.pt",
        dataset=(ROOT / "insect12c.yaml").resolve(),
        runs=(ROOT / "runs/grid_search").resolve(),
        results=ROOT / "results/grid_search",
    )
    if not settings.stock_weights.is_file():
        raise SystemExit(f"Missing stock weights: {settings.stock_weights}")
    if not settings.dataset.is_file():
        raise SystemExit(f"Missing dataset config: {settings.dataset}")

    settings.runs.mkdir(parents=True, exist_ok=True)
    leaderboard_path = settings.results / "leaderboard.csv"
    rows = []
    for trial in trials:
        name = run_name(trial, settings.epochs, settings.batch_size)
        folder = settings.runs / name
        expected = expected_args(trial, settings)
        summary = completed_summary(folder, expected, settings.epochs)
        if summary is not None:
            print(f"\nSkipping finished trial {name}", flush=True)
            rows.append(leaderboard_row(trial, settings, folder, summary))
            continue
        park_unfinished(folder)
        print(f"\nTraining {name}", flush=True)
        print(f"  lr0={_num(trial['lr0'])} weight_decay={_num(trial['weight_decay'])} "
              f"momentum={_num(trial['momentum'])} mosaic={_num(trial['mosaic'])}", flush=True)
        try:
            trained = train_model(
                name, settings.epochs, trial["mosaic"], settings, recall_patience=0,
                lr0=trial["lr0"], weight_decay=trial["weight_decay"], momentum=trial["momentum"],
            )
        except KeyboardInterrupt:
            write_leaderboard(leaderboard_path, rows)
            print(f"\nStopped. Rerun the same command to continue. Leaderboard: {leaderboard_path}", flush=True)
            raise
        except Exception:
            error = traceback.format_exc().strip().splitlines()[-1]
            print(traceback.format_exc(), flush=True)
            print(f"Trial {name} failed ({error}). Continuing with the next trial.", flush=True)
            rows.append(leaderboard_row(trial, settings, folder if folder.exists() else None, None, error))
            write_leaderboard(leaderboard_path, rows)
            continue
        summary = json.loads((trained / "run_summary.json").read_text(encoding="utf-8"))
        rows.append(leaderboard_row(trial, settings, trained, summary))
        ordered = write_leaderboard(leaderboard_path, rows)
        print(f"Validation recall {summary['best_recall']:.3f} at epoch {summary['best_epoch']}.", flush=True)
        print(f"Leaderboard: {leaderboard_path}", flush=True)
        print_leaderboard(ordered)

    ordered = write_leaderboard(leaderboard_path, rows)
    print_leaderboard(ordered)
    print(f"Leaderboard: {leaderboard_path}", flush=True)


if __name__ == "__main__":
    main()
