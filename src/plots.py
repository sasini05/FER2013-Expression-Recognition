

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