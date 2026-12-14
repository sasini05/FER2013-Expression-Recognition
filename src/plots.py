

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES, SEED
from src.utils import ensure_dir

# Consistent, colour-blind-friendly series colours used in every figure (in this fixed order)
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT_COLOR = "#333333"
GRID_COLOR = "#e5e5e5"


def style_axes(ax) -> None:
    """Apply a clean, consistent style: light horizontal grid, no top/right borders."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_COLOR)


def save_figure(fig, path, dpi: int = 200) -> None:
    """Save a figure as PNG for the report."""
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"Saved figure: {path.name}")


def plot_grouped_bars(table: pd.DataFrame, columns, labels, title: str, ylabel: str,
                      value_format: str = "{:.0f}"):
    """Grouped bar chart: one group per class (table index), one bar per column."""
    x = np.arange(len(table))
    n_series = len(columns)
    width = 0.8 / n_series

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (column, label) in enumerate(zip(columns, labels)):
        offset = (i - (n_series - 1) / 2) * width
        bars = ax.bar(x + offset, table[column], width * 0.92, label=label,
                      color=SERIES_COLORS[i])
        ax.bar_label(bars, labels=[value_format.format(v) for v in table[column]],
                     fontsize=8, color=TEXT_COLOR, padding=2)

    ax.set_xticks(x, [name.capitalize() for name in table.index])
    ax.set_ylabel(ylabel, color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=12)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_sample_grid(split_df: pd.DataFrame, data_dir, n_per_class: int = 8, seed: int = SEED):
    """Grid of random example images: one row per class."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(NUM_CLASSES, n_per_class,
                             figsize=(n_per_class * 1.1, NUM_CLASSES * 1.2))
    for row, class_name in enumerate(CLASS_NAMES):
        paths = split_df.loc[split_df["label"] == class_name, "path"].to_numpy()
        chosen = rng.choice(paths, size=min(n_per_class, len(paths)), replace=False)
        for col in range(n_per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(chosen):
                image = Image.open(Path(data_dir) / chosen[col]).convert("L")
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].text(-0.15, 0.5, class_name.capitalize(), transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=10, color=TEXT_COLOR)
    fig.suptitle("Random training examples per class", x=0.02, ha="left", color=TEXT_COLOR)
    fig.tight_layout()
    return fig


def plot_mean_faces(split_df: pd.DataFrame, data_dir):
    """Average image of each class - shows the typical face position and expression cues."""
    fig, axes = plt.subplots(1, NUM_CLASSES, figsize=(NUM_CLASSES * 1.6, 2.4))
    for ax, class_name in zip(axes, CLASS_NAMES):
        paths = split_df.loc[split_df["label"] == class_name, "path"]
        total = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
        for rel_path in paths:
            image = Image.open(Path(data_dir) / rel_path).convert("L")
            total += np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float64)
        ax.imshow(total / len(paths), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{class_name.capitalize()}\n(n={len(paths)})", fontsize=9, color=TEXT_COLOR)
        ax.axis("off")
    fig.suptitle("Mean face per class (training split)", x=0.02, ha="left", color=TEXT_COLOR)
    fig.tight_layout()
    return fig



# ===========================================================================
# Phase 3: training curves and confusion matrices
# ===========================================================================
def plot_training_curves(history: pd.DataFrame, best_epoch: int = None, title: str = "Training curves"):
    """Three panels: loss, accuracy (train vs validation) and validation macro-F1.

    A dashed line marks the best epoch (the checkpoint that was kept).
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [
        ("Loss", [("train_loss", "Training"), ("val_loss", "Validation")]),
        ("Accuracy", [("train_accuracy", "Training"), ("val_accuracy", "Validation")]),
        ("Validation macro-F1", [("val_macro_f1", "Validation")]),
    ]
    for ax, (ylabel, series) in zip(axes, panels):
        for column, label in series:
            color = SERIES_COLORS[1] if label == "Validation" else SERIES_COLORS[0]
            ax.plot(history["epoch"], history[column], label=label, color=color, linewidth=2)
        if best_epoch is not None:
            ax.axvline(best_epoch, color="#999999", linestyle="--", linewidth=1,
                       label=f"Best epoch ({best_epoch})")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # whole-number epochs only
        ax.set_xlabel("Epoch", color=TEXT_COLOR)
        ax.set_ylabel(ylabel, color=TEXT_COLOR)
        ax.legend(frameon=False, fontsize=9)
        style_axes(ax)
    fig.suptitle(title, x=0.02, ha="left", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, title: str = "Confusion matrix", normalized: bool = False):
    """Heatmap of a confusion matrix (rows = true class, columns = predicted class)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04,
                 label="Proportion of true class" if normalized else "Number of images")

    labels = [name.capitalize() for name in CLASS_NAMES]
    ax.set_xticks(range(NUM_CLASSES), labels, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES), labels)
    ax.set_xlabel("Predicted class", color=TEXT_COLOR)
    ax.set_ylabel("True class", color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=12)

    threshold = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            text = f"{cm[i, j]:.2f}" if normalized else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > threshold else TEXT_COLOR)
    fig.tight_layout()
    return fig



# ===========================================================================
# Phase 4: multi-seed curves, per-class metrics, error analysis
# ===========================================================================
def plot_seed_curves(histories: dict, title: str = "Training curves (mean ± std over seeds)"):
    """Loss, accuracy and validation macro-F1 averaged over seeds, with a ±1 std band.

    histories: {seed: history DataFrame}
    """
    combined = pd.concat([h.assign(seed=s) for s, h in histories.items()], ignore_index=True)
    grouped = combined.groupby("epoch")
    mean, std = grouped.mean(numeric_only=True), grouped.std(numeric_only=True).fillna(0)
    epochs = mean.index

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [
        ("Loss", [("train_loss", "Training"), ("val_loss", "Validation")]),
        ("Accuracy", [("train_accuracy", "Training"), ("val_accuracy", "Validation")]),
        ("Validation macro-F1", [("val_macro_f1", "Validation")]),
    ]
    for ax, (ylabel, series) in zip(axes, panels):
        for column, label in series:
            color = SERIES_COLORS[1] if label == "Validation" else SERIES_COLORS[0]
            ax.plot(epochs, mean[column], label=label, color=color, linewidth=2)
            ax.fill_between(epochs, mean[column] - std[column], mean[column] + std[column],
                            color=color, alpha=0.2, linewidth=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch", color=TEXT_COLOR)
        ax.set_ylabel(ylabel, color=TEXT_COLOR)
        ax.legend(frameon=False, fontsize=9)
        style_axes(ax)
    fig.suptitle(f"{title}  (n = {len(histories)} seeds)", x=0.02, ha="left",
                 color=TEXT_COLOR, fontsize=12)
    fig.tight_layout()
    return fig


def plot_per_class_metrics(summary: pd.DataFrame, title: str = "Per-class validation metrics"):
    """Grouped bars of precision, recall and F1 per class (mean over seeds, error bar = std)."""
    x = np.arange(len(summary))
    metrics = ["precision", "recall", "f1"]
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, metric in enumerate(metrics):
        offset = (i - (len(metrics) - 1) / 2) * width
        mean = summary[f"{metric}_mean"].to_numpy()
        std = summary[f"{metric}_std"].fillna(0).to_numpy()
        # Error bars clipped to the valid score range [0, 1]
        error = np.vstack([np.minimum(std, mean), np.minimum(std, 1 - mean)])
        ax.bar(x + offset, mean, width * 0.92, yerr=error, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#555555"},
               label=metric.capitalize() if metric != "f1" else "F1", color=SERIES_COLORS[i])
    ax.set_xticks(x, [f"{name.capitalize()}\n(n={int(n)})"
                      for name, n in zip(summary.index, summary["support"])])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score", color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=12, pad=28)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_misclassified_examples(predictions: pd.DataFrame, data_dir, pairs, n_per_pair: int = 6,
                                title: str = "Most confident validation errors"):
    """One row per (true, predicted) pair, showing the most confident wrong predictions.

    Pairs with no such errors in `predictions` are skipped.
    """
    pairs = [(t, p) for t, p in pairs
             if ((predictions["true_label"] == t) & (predictions["pred_label"] == p)).any()]
    if not pairs:
        raise ValueError("None of the requested (true, predicted) pairs occur in these predictions.")
    fig, axes = plt.subplots(len(pairs), n_per_pair,
                             figsize=(n_per_pair * 1.3, len(pairs) * 1.55), squeeze=False)
    for row, (true_label, pred_label) in enumerate(pairs):
        errors = predictions[(predictions["true_label"] == true_label)
                             & (predictions["pred_label"] == pred_label)]
        errors = errors.sort_values("confidence", ascending=False).head(n_per_pair)
        for col in range(n_per_pair):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(errors):
                item = errors.iloc[col]
                image = Image.open(Path(data_dir) / item["path"]).convert("L")
                ax.imshow(image, cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{item['confidence']:.2f}", fontsize=8, color=TEXT_COLOR)
        axes[row, 0].text(-0.12, 0.5, f"{true_label.capitalize()}\n→ {pred_label.capitalize()}",
                          transform=axes[row, 0].transAxes, ha="right", va="center",
                          fontsize=9, color=TEXT_COLOR)
    fig.suptitle(f"{title} (true → predicted; number = model confidence)",
                 x=0.02, ha="left", color=TEXT_COLOR, fontsize=11)
    fig.tight_layout()
    return fig


def plot_confidence_histogram(predictions: pd.DataFrame,
                              title: str = "Prediction confidence: correct vs incorrect"):
    """Distribution of the model's top-class probability for correct and wrong predictions."""
    correct = predictions["true_label"] == predictions["pred_label"]
    bins = np.linspace(0, 1, 21)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (mask, label) in enumerate([(correct, "Correct"), (~correct, "Incorrect")]):
        ax.hist(predictions.loc[mask, "confidence"], bins=bins, histtype="step", linewidth=2,
                density=True, color=SERIES_COLORS[i], label=f"{label} (n={int(mask.sum())})")
    ax.set_xlabel("Confidence (highest softmax probability)", color=TEXT_COLOR)
    ax.set_ylabel("Density", color=TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=12)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    return fig



# ===========================================================================
# Phase 5: comparing experiments
# ===========================================================================
REFERENCE_COLOR = "#555555"
EXPERIMENT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
                     "#ec4647"]


def plot_experiment_comparison(seed_table: pd.DataFrame, reference: str, metric: str = "val_macro_f1",
                               ylabel: str = "Validation macro-F1",
                               title: str = "Experiment comparison (mean ± std over seeds)"):
    """Bar per experiment (mean), error bar (std), dots (individual seeds), dashed reference line."""
    experiments = list(dict.fromkeys(seed_table["experiment"]))
    stats = seed_table.groupby("experiment")[metric].agg(["mean", "std"]).reindex(experiments)
    x = np.arange(len(experiments))
    colors = [REFERENCE_COLOR if e == reference else SERIES_COLORS[0] for e in experiments]

    fig, ax = plt.subplots(figsize=(max(8, 1.4 * len(experiments)), 4.8))
    ax.bar(x, stats["mean"], 0.6, yerr=stats["std"].fillna(0), capsize=4, color=colors,
           error_kw={"elinewidth": 1, "ecolor": "#333333"})
    for i, experiment in enumerate(experiments):
        seeds = seed_table.loc[seed_table["experiment"] == experiment, metric]
        ax.scatter(np.full(len(seeds), i), seeds, s=18, color="white", edgecolor="#333333", zorder=3)
        ax.text(i, stats.loc[experiment, "mean"] + stats["std"].fillna(0).max() + 0.004,
                f"{stats.loc[experiment, 'mean']:.3f}", ha="center", va="bottom", fontsize=9,
                color=TEXT_COLOR)
    ax.axhline(stats.loc[reference, "mean"], color=REFERENCE_COLOR, linestyle="--", linewidth=1)

    low = (seed_table[metric].min() - 0.03)
    high = (seed_table[metric].max() + 0.03)
    ax.set_ylim(max(0, low), min(1, high))
    ax.set_xticks(x, experiments, rotation=20, ha="right")
    ax.set_ylabel(ylabel, color=TEXT_COLOR)
    ax.set_title(f"{title}\nGrey = {reference}; dots = individual seeds; dashed line = {reference} mean",
                 color=TEXT_COLOR, loc="left", fontsize=11)
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_experiment_curves(histories_by_experiment: dict, reference: str,
                           title: str = "Validation behaviour per experiment (mean over seeds)"):
    """Mean validation macro-F1, validation loss and train-validation accuracy gap per epoch.

    histories_by_experiment: {experiment: {seed: history DataFrame}}
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    panels = [("val_macro_f1", "Validation macro-F1"), ("val_loss", "Validation loss"),
              ("gap", "Train − validation accuracy")]
    color_index = 0
    for experiment, histories in histories_by_experiment.items():
        combined = pd.concat(histories.values(), ignore_index=True)
        combined["gap"] = combined["train_accuracy"] - combined["val_accuracy"]
        mean = combined.groupby("epoch").mean(numeric_only=True)
        if experiment == reference:
            style = {"color": REFERENCE_COLOR, "linestyle": "--", "linewidth": 2}
        else:
            style = {"color": EXPERIMENT_COLORS[color_index % len(EXPERIMENT_COLORS)], "linewidth": 1.8}
            color_index += 1
        for ax, (column, _) in zip(axes, panels):
            ax.plot(mean.index, mean[column], label=experiment, **style)
    for ax, (_, ylabel) in zip(axes, panels):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch", color=TEXT_COLOR)
        ax.set_ylabel(ylabel, color=TEXT_COLOR)
        style_axes(ax)
    axes[-1].legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(title, x=0.02, ha="left", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout()
    return fig


def plot_per_class_delta(delta: pd.DataFrame, title: str = "Change in per-class F1 vs baseline"):
    """Heatmap of per-class changes (rows = experiments, columns = classes).

    Blue = better than the reference, red = worse, grey = no change.
    """
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("diverging", ["#ec4647", "#efefef", "#257de0"])
    limit = max(0.01, float(np.nanmax(np.abs(delta.to_numpy()))))

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(delta) + 1.8))
    image = ax.imshow(delta.to_numpy(), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="Δ F1 (experiment − reference)")
    ax.set_xticks(range(delta.shape[1]), [c.capitalize() for c in delta.columns])
    ax.set_yticks(range(delta.shape[0]), delta.index)
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            value = delta.iat[i, j]
            ax.text(j, i, f"{value:+.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > 0.6 * limit else TEXT_COLOR)
    ax.set_title(title, color=TEXT_COLOR, loc="left", fontsize=12)
    fig.tight_layout()
    return fig