"""Save grid-search results and draw the notebook's comparison charts."""

import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import polars as pl
from IPython.display import display

from . import plots, runs, training
from .settings import REPO_ROOT


def saved_project_path(value):
    """Resolve recorded artifact paths relative to this checkout, including older absolute paths."""
    text = str(value).replace("\\", "/")
    parts = text.split("/")
    for folder in ("models", "results", "data"):
        if folder in parts:
            return REPO_ROOT.joinpath(*parts[parts.index(folder):])
    path = Path(text)
    return path if path.is_absolute() else REPO_ROOT / path


def run_grid(trials, settings, *, allow_training=True):
    """Reuse matching saved models, train missing ones, and save results after each trial."""
    plan = {
        "settings": asdict(settings), "trials": trials,
        "ultralytics": version("ultralytics"), "torch": version("torch"),
        "selection": "validation recall, then precision, then earlier epoch",
    }
    settings.results.mkdir(parents=True, exist_ok=True)
    (settings.results / "search_plan.json").write_text(json.dumps(plan, indent=2, default=str), encoding="utf-8")
    completed_rows = {}
    completed_histories = {}


    def save_result(label, folder):
        summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
        history = training.read_history(
            folder / summary["history"], settings, expected_epochs=summary["epochs_completed"],
        )
        best = history.filter(pl.col("epoch") == summary["best_epoch"]).row(0, named=True)
        precision, recall = best["val_precision"], best["val_recall"]
        options = trials[label]
        completed_histories[label] = history.with_columns(
            pl.lit(label).alias("trial"),
            *[pl.lit(options[key]).alias(key) for key in ("lr0", "weight_decay", "momentum")],
        )
        completed_rows[label] = {
            "trial": label,
            "lr0": options["lr0"], "weight_decay": options["weight_decay"], "momentum": options["momentum"],
            "epochs_completed": summary["epochs_completed"], "best_epoch": summary["best_epoch"],
            "val_recall": recall, "val_precision": precision,
            "val_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "val_tp": best["val_tp"], "val_fp": best["val_fp"], "val_fn": best["val_fn"],
            "val_mAP50_at_cutoff": best["val_mAP50"],
            "checkpoint": str(folder / summary["checkpoint"]),
            "final_checkpoint": str(folder / summary["final_checkpoint"]),
            "history": str(folder / summary["history"]),
        }
        leaderboard = pl.DataFrame(list(completed_rows.values())).sort(
            ["val_recall", "val_precision", "best_epoch", "trial"],
            descending=[True, True, False, False],
        )
        all_history = pl.concat(list(completed_histories.values())).sort("trial", "epoch")
        for name, table in (("leaderboard", leaderboard), ("training_history", all_history)):
            temporary = settings.results / f"{name}.tmp.csv"
            table.write_csv(temporary)
            temporary.replace(settings.results / f"{name}.csv")
        winner = leaderboard.row(0, named=True)
        selection = {
            "complete": len(completed_rows) == len(trials),
            "completed_trials": len(completed_rows), "planned_trials": len(trials),
            "selection": plan["selection"], "winner": winner,
            "training_options": trials[winner["trial"]], "settings": plan["settings"],
        }
        temporary = settings.results / "best_config.tmp.json"
        temporary.write_text(json.dumps(selection, indent=2, default=str, allow_nan=False), encoding="utf-8")
        temporary.replace(settings.results / "best_config.json")
        print(f"Completed {len(completed_rows)}/{len(trials)}: {label}")
        print(f"Best so far: {winner['trial']} | recall {winner['val_recall']:.1%} | precision {winner['val_precision']:.1%}")
        plots.plot_experiment_history(label, history, summary["best_epoch"], settings.results / "learning_curves")


    # The shared queue checks completed runs before calling the trainer.
    trained_trials = []


    def train_missing_trial(*args, **kwargs):
        trained_trials.append(args[0])
        return training.train_model(*args, **kwargs)


    run_folders = runs.run_recipes(
        trials, {}, settings, train_missing_trial,
        on_completed=save_result, allow_training=allow_training,
    )
    if not trained_trials:
        print(f"No training needed: reused all {len(run_folders)} completed models.")
    else:
        print(f"Grid complete: trained {len(trained_trials)} new models and reused {len(run_folders) - len(trained_trials)}.")
    print("All checkpoints, epoch histories, and results are saved.")
    return run_folders


def show_results(settings):
    """Display the saved validation scores and return the ranked results table."""
    leaderboard_path = settings.results / "leaderboard.csv"
    if not leaderboard_path.is_file():
        print("No saved results yet. Complete at least one trial first.")
    else:
        leaderboard = pl.read_csv(leaderboard_path)
        selection = json.loads((settings.results / "best_config.json").read_text(encoding="utf-8"))
        display(leaderboard.select(
            "lr0", "weight_decay", "momentum", "epochs_completed", "best_epoch",
            (pl.col("val_recall") * 100).round(2).alias("Recall (%)"),
            (pl.col("val_precision") * 100).round(2).alias("Precision (%)"),
            (pl.col("val_f1") * 100).round(2).alias("F1 (%)"),
            "val_tp", "val_fp", "val_fn",
        ))
        best = leaderboard.row(0, named=True)
        status = "Grid winner" if selection["complete"] else "Best completed trial so far"
        print(f"{len(leaderboard)}/{selection['planned_trials']} completed. {status}: {best['trial']}")
        print(f"Best validation epoch: {best['best_epoch']}")
        print(f"Checkpoint: {best['checkpoint']}")
        print(f"Final weights: {best['final_checkpoint']}")

        fig, ax = plt.subplots(figsize=(11, max(4, 0.42 * len(leaderboard) + 1.5)))
        positions = list(range(len(leaderboard)))
        ax.barh([y - 0.18 for y in positions], leaderboard["val_recall"] * 100, 0.36, label="Recall")
        ax.barh([y + 0.18 for y in positions], leaderboard["val_precision"] * 100, 0.36, label="Precision")
        ax.set_yticks(positions, leaderboard["trial"].to_list(), fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Validation score (%)")
        ax.set_title(f"Best validation checkpoint per trial ({len(leaderboard)}/{selection['planned_trials']} completed)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, frameon=False)
        fig.tight_layout()
        fig.savefig(settings.results / "validation_comparison.png", dpi=170, bbox_inches="tight")
        display(fig)
        plt.close(fig)
        return leaderboard


def show_curves(settings, trial=None):
    """Show saved validation curves and one model's detailed training curves."""
    history_path = settings.results / "training_history.csv"
    if not history_path.is_file():
        print("No saved epoch histories yet. Complete at least one trial first.")
    else:
        saved_history = pl.read_csv(history_path)
        saved_leaderboard = pl.read_csv(settings.results / "leaderboard.csv")
        saved_selection = json.loads((settings.results / "best_config.json").read_text(encoding="utf-8"))
        learning_rates = sorted(saved_history["lr0"].unique().to_list())
        weight_decays = sorted(saved_history["weight_decay"].unique().to_list())
        momentums = sorted(saved_history["momentum"].unique().to_list())
        colors = {lr: plt.get_cmap("tab10")(i % 10) for i, lr in enumerate(learning_rates)}
        fig, axes = plt.subplots(
            len(weight_decays), len(momentums), squeeze=False, sharex=True, sharey=True,
            figsize=(max(5, 4 * len(momentums)), max(3.8, 3.2 * len(weight_decays))),
            layout="constrained",
        )
        for row, weight_decay in enumerate(weight_decays):
            for column, momentum in enumerate(momentums):
                ax = axes[row, column]
                for lr0 in learning_rates:
                    measured = saved_history.filter(
                        (pl.col("weight_decay") == weight_decay)
                        & (pl.col("momentum") == momentum) & (pl.col("lr0") == lr0)
                    ).sort("epoch")
                    if not measured.is_empty():
                        ax.plot(measured["epoch"], measured["val_recall"] * 100,
                                color=colors[lr0], linewidth=1.6)
                ax.set_title(f"Weight decay {weight_decay:g}, momentum {momentum:g}", fontsize=10)
                ax.set_ylim(0, 100)
                ax.grid(axis="y", alpha=0.2)
                if row == len(weight_decays) - 1:
                    ax.set_xlabel("Training epoch")
                if column == 0:
                    ax.set_ylabel("Validation recall (%)")
        count = saved_history["trial"].n_unique()
        fig.suptitle(f"Validation recall over training: {count}/{saved_selection['planned_trials']} trials", fontsize=14)
        fig.legend(
            [Line2D([], [], color=colors[lr], label=f"Learning rate {lr:g}") for lr in learning_rates],
            [f"Learning rate {lr:g}" for lr in learning_rates],
            loc="lower center", bbox_to_anchor=(0.5, -0.04), ncols=min(4, len(learning_rates)), frameon=False,
        )
        fig.savefig(settings.results / "validation_curves.png", dpi=170, bbox_inches="tight")
        display(fig)
        plt.close(fig)

        trial_to_show = trial or saved_leaderboard["trial"][0]
        chosen = saved_leaderboard.filter(pl.col("trial") == trial_to_show).row(0, named=True)
        plots.plot_experiment_history(
            trial_to_show, saved_history.filter(pl.col("trial") == trial_to_show),
            chosen["best_epoch"], settings.results / "learning_curves",
        )
