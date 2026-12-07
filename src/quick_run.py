"""Train a reported grid-search recipe on the full training split."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter


def recipe_options(root, recipe):
    """Read the recorded settings for either reported grid configuration."""
    if recipe == "validation-winner":
        source = root / "results/all_augmentation_grid_search/best_config.json"
        selected = json.loads(source.read_text(encoding="utf-8"))
        return source, selected["winner"]["trial"], dict(selected["training_options"])

    source = root / (
        "models/trained/all_augmentation_grid_search/augmentations/"
        "lr-0-002-wd-0-0001-momentum-0-9-d0ba1fae4ab4/export_manifest.json"
    )
    exported = json.loads(source.read_text(encoding="utf-8"))
    # The wrapper supplies these shared arguments and paths through ExperimentSettings.
    managed = {"epochs", "batch", "imgsz", "seed", "data", "model", "single_cls",
               "patience", "val", "save", "workers"}
    options = {key: value for key, value in exported["signature"][0].items() if key not in managed}
    return source, exported["label"], options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=("validation-winner", "test-best"), default="validation-winner",
                        help="validation-winner uses the original quick-run recipe; test-best uses the reported 90.4%% test-recall recipe.")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3; use 100 for the full recipe).")
    parser.add_argument("--device", default="auto", help="auto selects CUDA when available; otherwise cpu. Also accepts 0, cpu, etc.")
    parser.add_argument("--retrain", action="store_true", help="Train a new model in a separate timestamped folder, even when saved results exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print the configuration without training or writing outputs.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")

    root = Path(__file__).resolve().parents[1]
    source, trial, options = recipe_options(root, args.recipe)
    options["device"] = args.device
    result_dir = Path("results/quick_run")
    run_dir = Path("runs/quick_run")
    checkpoint_dir = Path("models/trained/quick_run")
    if args.recipe != "validation-winner":
        result_dir = result_dir / args.recipe
        run_dir = run_dir / args.recipe
        checkpoint_dir = checkpoint_dir / args.recipe
    result_dir = result_dir / f"epochs_{args.epochs}"
    if args.retrain:
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = run_dir / "repeats" / attempt
        checkpoint_dir = checkpoint_dir / "repeats" / attempt
    configuration = {
        "recipe": args.recipe,
        "grid_trial": trial,
        "recipe_source": source.relative_to(root).as_posix(),
        "epochs": args.epochs,
        "batch_size": 4,
        "image_size": 640,
        "seed": 0,
        "confidence": 0.25,
        "nms_iou": 0.45,
        "training_split": "Full data/INSECT12C/train split; validation uses data/INSECT12C/val.",
        "training_options": options,
        "retrain": args.retrain,
        "results": result_dir.as_posix(),
        "checkpoints": checkpoint_dir.as_posix(),
        "training_logs": run_dir.as_posix(),
    }
    if args.dry_run:
        print(json.dumps(configuration, indent=2))
        return

    import matplotlib
    import torch

    matplotlib.use("Agg")
    from .notebook_helpers import plots, runs, training
    from .notebook_helpers.settings import ExperimentSettings

    if args.device == "auto":
        options["device"] = "0" if torch.cuda.is_available() else "cpu"
    settings = ExperimentSettings(
        epochs=args.epochs,
        batch_size=configuration["batch_size"],
        image_size=configuration["image_size"],
        seed=configuration["seed"],
        confidence=configuration["confidence"],
        nms_iou=configuration["nms_iou"],
        stock_weights=root / "models/yolov8s-worldv2.pt",
        photos=root / "data/INSECT12C",
        dataset=root / "insect12c.yaml",
        runs=root / run_dir,
        trained=root / checkpoint_dir,
        results=root / result_dir,
    )
    settings.results.mkdir(parents=True, exist_ok=True)
    summary_path = settings.results / "summary.json"
    previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    recorded_times = dict(previous.get("recorded_execution_seconds", {}))
    if previous.get("checkpoint") and not previous.get("reused_completed_run", True):
        recorded_times.setdefault(previous["checkpoint"], previous.get("elapsed_seconds"))
    (settings.results / "configuration.json").write_text(
        json.dumps(configuration, indent=2) + "\n", encoding="utf-8",
    )
    print(f"All augmentations ({args.recipe}: {trial}), {args.epochs} epochs, device={options['device']}; full training split.")
    if args.epochs < 100:
        print("This shortened run demonstrates the training pipeline; it does not reproduce the 100-epoch scores.")
    started = perf_counter()
    trained_new_model = False

    def train_missing(*train_args, **train_kwargs):
        nonlocal trained_new_model
        trained_new_model = True
        return training.train_model(*train_args, **train_kwargs)

    label = "All augmentations"
    folders = runs.run_recipes({label: options}, {}, settings, train_missing)
    folder = folders[label]
    run = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
    history = training.read_history(folder / run["history"], settings, expected_epochs=args.epochs)
    history.write_csv(settings.results / "training_history.csv")
    best = history.filter(history["epoch"] == run["best_epoch"]).row(0, named=True)
    curve = plots.plot_experiment_history(label, history, run["best_epoch"], settings.results)
    checkpoint = (folder / run["checkpoint"]).relative_to(root).as_posix()
    elapsed = round(perf_counter() - started, 2)
    if trained_new_model:
        recorded_times[checkpoint] = elapsed
    summary = {
        "epochs_completed": run["epochs_completed"],
        "best_epoch": run["best_epoch"],
        "selection": "validation recall, then precision, then earlier epoch",
        "validation": {key.removeprefix("val_"): value for key, value in best.items() if key.startswith("val_")},
        "reused_completed_run": not trained_new_model,
        "elapsed_seconds": recorded_times.get(checkpoint),
        "invocation_elapsed_seconds": elapsed,
        "recorded_execution_seconds": recorded_times,
        "checkpoint": checkpoint,
        "final_checkpoint": (folder / run["final_checkpoint"]).relative_to(root).as_posix(),
        "history": (result_dir / "training_history.csv").as_posix(),
        "curves": curve.relative_to(root).as_posix(),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved results: {result_dir.as_posix()}/summary.json")


if __name__ == "__main__":
    main()
