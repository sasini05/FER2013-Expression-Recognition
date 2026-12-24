import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from src.config import CLASS_NAMES, NUM_CLASSES

LABELS = list(range(NUM_CLASSES))

def compute_metrics(y_true, y_pred) -> dict:
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
    }


def per_class_metrics(y_true, y_pred) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average=None,
        zero_division=0,
    )
    table = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        },
        index=pd.Index(CLASS_NAMES, name="class"),
    )
    return table.round(4)


def compute_confusion_matrix(y_true, y_pred, normalize: bool = False) -> np.ndarray:
    return confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
        normalize="true" if normalize else None,
    )


def top_confusions(y_true, y_pred, k: int = 8) -> pd.DataFrame:
    """Return the k most frequent incorrect class predictions."""
    counts = compute_confusion_matrix(y_true, y_pred)
    rows = []

    for t in LABELS:
        class_total = counts[t].sum()
        for p in LABELS:
            if t != p and counts[t, p] > 0:
                rows.append(
                    {
                        "true": CLASS_NAMES[t],
                        "predicted": CLASS_NAMES[p],
                        "count": int(counts[t, p]),
                        "pct_of_true_class": round(
                            100 * counts[t, p] / class_total,
                            2,
                        ),
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=["true", "predicted", "count", "pct_of_true_class"]
        )

    return (
        pd.DataFrame(rows)
        .sort_values("count", ascending=False)
        .head(k)
        .reset_index(drop=True)
    )
