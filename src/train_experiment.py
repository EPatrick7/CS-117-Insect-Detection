"""Train one published experiment into separate reproduction folders.

Examples from the repository root:
    python -m src.train_experiment --experiment combined-all --dry-run
    python -m src.train_experiment --experiment mosaic-only --device auto
    python -m src.train_experiment --experiment checkin --epochs 1 --device cpu
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "src/configs/training"
EXPERIMENTS = (
    "checkin", "no-augmentation", "mosaic-only", "shifts-zoom", "hsv",
    "horizontal-flip", "combined-no-mosaic", "combined-all",
)

# The wrapper supplies these paths and shared scoring settings explicitly.
MANAGED_ARGUMENTS = {
    "task", "mode", "model", "data", "epochs", "batch", "imgsz", "seed",
    "workers", "single_cls", "val", "save", "plots", "project", "name",
    "exist_ok", "save_dir", "resume", "device",
}


def historical_dataset(run_root):
    """Stage image links and separate label copies without changing the source data."""
    import yaml

    train = run_root / "historical_data/train"
    train.mkdir(parents=True, exist_ok=True)
    overlay = ROOT / "data/historical_labels"
    provenance = json.loads((overlay / "provenance.json").read_text(encoding="utf-8"))
    old_labels = set(provenance["files"])
    source_train = ROOT / "data/INSECT12C/train"
    for source in sorted(source_train.iterdir()):
        if source.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        destination = train / source.name
        if not destination.exists():
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        label = source.with_suffix(".txt")
        original = overlay / label.name if label.name in old_labels else label
        if not original.is_file():
            raise FileNotFoundError(f"Missing training label: {original}")
        # Labels are copies: restoring an old box cannot change the current dataset.
        (train / label.name).write_bytes(original.read_bytes())

    config = yaml.safe_load((ROOT / "insect12c.yaml").read_text(encoding="utf-8"))
    config["path"] = str(ROOT)
    config["train"] = str(train)
    for split in ("val", "test"):
        config[split] = str(ROOT / config[split])
    dataset = run_root / "historical_data/insect12c.yaml"
    dataset.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return dataset


def read_plan(experiment, epochs=None, device="auto"):
    """Read the archived recipe; this function does not create output files."""
    import yaml

    provenance = json.loads((CONFIGS / "provenance.json").read_text(encoding="utf-8"))[experiment]
    original = yaml.safe_load((CONFIGS / provenance["arguments_file"]).read_text(encoding="utf-8"))
    run_root = ROOT / "runs/reproduction" / experiment
    historical = provenance["training_labels"] == "before-4630e48"
    options = {key: value for key, value in original.items() if key not in MANAGED_ARGUMENTS}
    options["device"] = device
    overrides = {}
    if epochs is not None and epochs != original["epochs"]:
        overrides["epochs"] = epochs
        # An explicit new budget should finish that budget, including check-in trials.
        if options.get("patience", 0):
            options["patience"] = 0
            overrides["patience"] = 0
    return {
        "experiment": experiment,
        "source_configuration": f"src/configs/training/{provenance['arguments_file']}",
        "source_checkpoint": provenance["published_checkpoint"],
        "epochs": epochs if epochs is not None else original["epochs"],
        "published_epochs": original["epochs"],
        "overrides": overrides,
        "batch_size": original["batch"],
        "image_size": original["imgsz"],
        "seed": original["seed"],
        "training_labels": provenance["training_labels"],
        "pipeline_version": provenance["pipeline_version"],
        "dataset": ((run_root / "historical_data/insect12c.yaml").relative_to(ROOT).as_posix()
                    if historical else "insect12c.yaml"),
        "runs": run_root.relative_to(ROOT).as_posix(),
        "trained": f"models/trained/reproduction/{experiment}",
        "results": f"results/reproduction/{experiment}",
        "training_options": options,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--epochs", type=int, help="override the published 3- or 100-epoch budget")
    parser.add_argument("--device", default="auto", help="auto selects CUDA device 0 when available; otherwise cpu")
    parser.add_argument("--dry-run", action="store_true", help="print the recipe and output paths without creating files or training")
    args = parser.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    plan = read_plan(args.experiment, args.epochs, args.device)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    # Direct script execution also works from the notebook directory.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch
    from src.notebook_helpers import runs, training
    from src.notebook_helpers.settings import ExperimentSettings

    os.chdir(ROOT)
    if args.device == "auto":
        plan["training_options"]["device"] = "0" if torch.cuda.is_available() else "cpu"
    if plan["training_labels"] == "before-4630e48":
        dataset = historical_dataset(ROOT / plan["runs"])
    else:
        dataset = ROOT / plan["dataset"]
    settings = ExperimentSettings(
        epochs=plan["epochs"], batch_size=plan["batch_size"], image_size=plan["image_size"],
        seed=plan["seed"], confidence=0.25, nms_iou=0.45, recall_patience=0,
        dataset=dataset, runs=ROOT / plan["runs"], trained=ROOT / plan["trained"],
        results=ROOT / plan["results"],
    )
    settings.results.mkdir(parents=True, exist_ok=True)
    (settings.results / "reproduction_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    pipeline_versions = ({args.experiment: plan["pipeline_version"]} if plan["pipeline_version"] else {})
    print(f"Training {args.experiment}: {settings.epochs} epochs, device {plan['training_options']['device']}.")
    print(f"Labels: {plan['training_labels']}; outputs: {plan['runs']}.")
    completed = runs.run_recipes(
        {args.experiment: plan["training_options"]}, pipeline_versions, settings, training.train_model,
    )
    folder = completed[args.experiment]
    summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
    result = {
        "experiment": args.experiment,
        "epochs_completed": summary["epochs_completed"],
        "selected_epoch": summary["best_epoch"],
        "validation_recall": summary["best_recall"],
        "validation_precision": summary["best_precision"],
        "selected_checkpoint": (folder / summary["checkpoint"]).relative_to(ROOT).as_posix(),
        "final_checkpoint": (folder / summary["final_checkpoint"]).relative_to(ROOT).as_posix(),
    }
    (settings.results / "training_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
