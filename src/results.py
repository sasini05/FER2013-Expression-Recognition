"""
results.py
----------
Load and summarise finished training runs (one folder per experiment and seed).

Used by notebooks/03_results_analysis.ipynb (Phase 4) and
scripts/compare_experiments.py (Phase 5), so every experiment is summarised
in exactly the same way.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import CLASS_NAMES, CLASS_TO_IDX
from src.metrics import compute_confusion_matrix, top_confusions
from src.utils import load_json

VAL_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "loss"]
SUMMARY_COLUMNS = ["val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1",
                   "val_weighted_f1", "val_loss", "best_epoch", "generalisation_gap", "training_minutes"]


# ---------------------------------------------------------------------------
# Finding and loading runs
# ---------------------------------------------------------------------------
def find_runs(runs_dir, experiment_name: str) -> list:
    """Finished run folders named '<experiment_name>_seed<N>', sorted by seed."""
    pattern = re.compile(rf"^{re.escape(experiment_name)}_seed(\d+)$")
    runs = [p for p in Path(runs_dir).iterdir()
            if p.is_dir() and pattern.match(p.name) and (p / "metrics.json").exists()]
    return sorted(runs, key=lambda p: int(pattern.match(p.name).group(1)))


def load_history(run_dir) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "history.csv")


def load_predictions(run_dir) -> pd.DataFrame:
    return pd.read_csv(Path(run_dir) / "val_predictions.csv")


def load_run_config(run_dir) -> dict:
    with open(Path(run_dir) / "config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# ---------------------------------------------------------------------------
# Controlled-experiment check
# ---------------------------------------------------------------------------
def _flatten(config: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


def config_differences(run_dirs, ignore=("seed",)) -> dict:
    """Settings that differ between runs, e.g. {'training.learning_rate': [0.001, 0.01]}.

    For the seeds of ONE experiment this should be empty (only the seed may differ).
    In Phase 5 it shows exactly which factor an experiment changed versus the baseline.
    """
    flats = [_flatten(load_run_config(d)) for d in run_dirs]
    keys = sorted(set().union(*flats) - set(ignore))
    differences = {}
    for key in keys:
        values = [flat.get(key, "<missing>") for flat in flats]
        if len({str(v) for v in values}) > 1:
            differences[key] = values
    return differences


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def run_metrics_table(run_dirs) -> pd.DataFrame:
    """One row per run: best epoch, validation metrics, generalisation gap, training time."""
    rows = []
    for run_dir in run_dirs:
        metrics = load_json(Path(run_dir) / "metrics.json")
        row = {"experiment": metrics["experiment_name"], "seed": metrics["seed"],
               "best_epoch": metrics["best_epoch"], "epochs_trained": metrics["epochs_trained"]}
        row.update({f"val_{key}": metrics["val"][key] for key in VAL_METRICS})
        row["train_accuracy_at_best"] = metrics["train_at_best_epoch"]["accuracy"]
        row["generalisation_gap"] = metrics["generalisation_gap_accuracy"]
        row["training_minutes"] = metrics["training_minutes"]
        row["num_parameters"] = metrics["num_parameters"]
        environment_file = Path(run_dir) / "environment.json"
        environment = load_json(environment_file) if environment_file.exists() else {}
        row["split_fingerprint"] = environment.get("split_fingerprint", "unknown")
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_seeds(table: pd.DataFrame, columns=SUMMARY_COLUMNS) -> pd.DataFrame:
    """Mean, standard deviation (sample, ddof=1), min and max over seeds for each metric."""
    stats = table[list(columns)].agg(["mean", "std", "min", "max"]).T
    stats["n_seeds"] = len(table)
    return stats.round(4)


def representative_seed(table: pd.DataFrame, metric: str = "val_macro_f1") -> int:
    """Seed whose result is closest to the MEDIAN over seeds.

    Figures for a single run use this seed rather than the best one, so they are
    typical of the experiment and not cherry-picked.
    """
    distance = (table[metric] - table[metric].median()).abs()
    ordered = table.assign(distance=distance).sort_values(["distance", "seed"])
    return int(ordered.iloc[0]["seed"])


def per_class_summary(run_dirs) -> pd.DataFrame:
    """Per-class precision / recall / F1: mean and std over seeds."""
    frames = []
    for run_dir in run_dirs:
        frame = pd.read_csv(Path(run_dir) / "per_class_metrics.csv")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    summary = combined.groupby("class")[["precision", "recall", "f1"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["support"] = combined.groupby("class")["support"].first()
    return summary.reindex(CLASS_NAMES).round(4)


def overfitting_table(run_dirs) -> pd.DataFrame:
    """When does each run start to overfit? Compares the best epoch with the final epoch."""
    rows = []
    for run_dir in run_dirs:
        history = load_history(run_dir)
        metrics = load_json(Path(run_dir) / "metrics.json")
        best = history.loc[history["epoch"] == metrics["best_epoch"]].iloc[0]
        final = history.iloc[-1]
        rows.append({
            "seed": metrics["seed"],
            "best_f1_epoch": int(best["epoch"]),
            "min_val_loss_epoch": int(history.loc[history["val_loss"].idxmin(), "epoch"]),
            "val_loss_at_best": round(best["val_loss"], 4),
            "val_loss_final": round(final["val_loss"], 4),
            "train_acc_at_best": round(best["train_accuracy"], 4),
            "train_acc_final": round(final["train_accuracy"], 4),
            "val_acc_final": round(final["val_accuracy"], 4),
            "gap_at_best": round(best["train_accuracy"] - best["val_accuracy"], 4),
            "gap_final": round(final["train_accuracy"] - final["val_accuracy"], 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Confusion analysis over seeds
# ---------------------------------------------------------------------------
def _labels_from_predictions(predictions: pd.DataFrame):
    y_true = predictions["true_label"].map(CLASS_TO_IDX).to_numpy()
    y_pred = predictions["pred_label"].map(CLASS_TO_IDX).to_numpy()
    return y_true, y_pred


def mean_confusion_matrix(run_dirs, normalize: bool = True) -> np.ndarray:
    """Average confusion matrix over seeds (row-normalised by default)."""
    matrices = [compute_confusion_matrix(*_labels_from_predictions(load_predictions(d)),
                                         normalize=normalize) for d in run_dirs]
    return np.mean(matrices, axis=0)


def top_confusions_over_seeds(run_dirs, k: int = 8) -> pd.DataFrame:
    """Most frequent misclassifications pooled over seeds (count = mean per run)."""
    y_true, y_pred = [], []
    for run_dir in run_dirs:
        t, p = _labels_from_predictions(load_predictions(run_dir))
        y_true.append(t)
        y_pred.append(p)
    table = top_confusions(np.concatenate(y_true), np.concatenate(y_pred), k=k)
    table["count"] = (table["count"] / len(run_dirs)).round(1)
    return table.rename(columns={"count": "mean_count_per_run"})




# ---------------------------------------------------------------------------
# Phase 5: comparing experiments
# ---------------------------------------------------------------------------
COMPARISON_METRICS = ["val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1",
                      "val_loss", "best_epoch", "training_minutes"]


def summarise_experiments(seed_table: pd.DataFrame, reference: str,
                          metrics=COMPARISON_METRICS, key: str = "val_macro_f1") -> pd.DataFrame:
    """One row per experiment: mean and std of each metric, plus the change vs the reference.

    'clear_improvement' is True only if the WORST seed of the experiment beats the BEST
    seed of the reference on `key` (the seed ranges do not overlap). This simple rule,
    fixed before looking at the results, decides which strategies enter the combined model.
    """
    order = list(dict.fromkeys(seed_table["experiment"]))            # keep the given order
    grouped = seed_table.groupby("experiment")
    rows = []
    reference_values = seed_table.loc[seed_table["experiment"] == reference, key]
    for experiment in order:
        values = grouped.get_group(experiment)
        row = {"experiment": experiment, "n_seeds": len(values)}
        for metric in metrics:
            row[f"{metric}_mean"] = values[metric].mean()
            row[f"{metric}_std"] = values[metric].std()
        row[f"delta_{key}"] = values[key].mean() - reference_values.mean()
        row["clear_improvement"] = (experiment != reference
                                    and values[key].min() > reference_values.max())
        rows.append(row)
    return pd.DataFrame(rows).set_index("experiment").round(4)


def per_class_comparison(run_dirs_by_experiment: dict, metric: str = "f1") -> pd.DataFrame:
    """Rows = experiments, columns = classes, values = mean per-class `metric` over seeds."""
    table = {experiment: per_class_summary(run_dirs)[f"{metric}_mean"]
             for experiment, run_dirs in run_dirs_by_experiment.items()}
    return pd.DataFrame(table).T[CLASS_NAMES].round(4)