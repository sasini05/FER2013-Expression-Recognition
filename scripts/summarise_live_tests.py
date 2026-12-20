"""
summarise_live_tests.py
-----------------------
Phase 8: summarise the live webcam tests logged by app/realtime_fer.py (space key).

Reads every CSV in results/live_tests/ (one per laptop/day - put all members' files there)
and reports, for the report's Task 3 evaluation:
  - overall: rows, testers, conditions, mean FPS
  - accuracy of shown labels, accuracy counting "Uncertain" as wrong, and the uncertain rate
  - per intended expression: trials, correct, uncertain, most common wrong prediction
  - per tester and per condition accuracy
  - a confusion matrix (intended vs predicted) figure

Usage (from the project root):
    python scripts/summarise_live_tests.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, FIGURES_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402
from src.utils import ensure_dir  # noqa: E402

LIVE_DIR = RESULTS_DIR / "live_tests"


def load_logs(folder: Path = LIVE_DIR) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        sys.exit(f"[STOP] No live-test CSV files in {folder}")
    logs = pd.concat([pd.read_csv(f).assign(file=f.name) for f in files], ignore_index=True)
    for col in ("uncertain", "correct"):
        logs[col] = logs[col].astype(str).str.lower().eq("true")
    logs["tester"] = logs["tester"].fillna("").replace("", "(not given)")
    logs["condition"] = logs["condition"].fillna("").replace("", "(not given)")
    logs["shown_correct"] = logs["correct"] & ~logs["uncertain"]
    return logs


def per_group(logs: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for value, group in logs.groupby(key):
        shown = group[~group["uncertain"]]
        wrong = group[~group["correct"]]["predicted"]
        rows.append({key: value, "trials": len(group),
                     "correct_incl_uncertain": round(group["correct"].mean(), 3),
                     "correct_and_shown": round(group["shown_correct"].mean(), 3),
                     "uncertain_rate": round(group["uncertain"].mean(), 3),
                     "accuracy_of_shown": round(shown["correct"].mean(), 3) if len(shown) else np.nan,
                     "most_common_wrong": wrong.mode().iloc[0] if len(wrong) else "-"})
    return pd.DataFrame(rows)


def main() -> None:
    logs = load_logs()
    ensure_dir(TABLES_DIR)
    ensure_dir(FIGURES_DIR)

    shown = logs[~logs["uncertain"]]
    print(f"Live tests: {len(logs)} rows from {logs['file'].nunique()} file(s) | testers: "
          f"{', '.join(sorted(logs['tester'].unique()))} | conditions: {', '.join(sorted(logs['condition'].unique()))}")
    print(f"Mean FPS {logs['fps'].mean():.1f} (min {logs['fps'].min():.1f})")
    print(f"Top prediction correct: {logs['correct'].mean():.1%} | shown labels correct: "
          f"{shown['correct'].mean() if len(shown) else float('nan'):.1%} | 'Uncertain': {logs['uncertain'].mean():.1%}")

    by_class = per_group(logs, "intended")
    by_class["intended"] = pd.Categorical(by_class["intended"], CLASS_NAMES, ordered=True)
    by_class = by_class.sort_values("intended")
    print("\nPer intended expression:")
    print(by_class.to_string(index=False))
    by_class.to_csv(TABLES_DIR / "live_test_per_expression.csv", index=False)

    for key in ("tester", "condition"):
        table = per_group(logs, key)
        print(f"\nPer {key}:")
        print(table.to_string(index=False))
        table.to_csv(TABLES_DIR / f"live_test_per_{key}.csv", index=False)

    counts = pd.crosstab(pd.Categorical(logs["intended"], CLASS_NAMES), pd.Categorical(logs["predicted"], CLASS_NAMES),
                         dropna=False)
    counts.to_csv(TABLES_DIR / "live_test_confusion_counts.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(counts.to_numpy(), cmap="Blues")
    ax.set_xticks(range(7), [c.capitalize() for c in CLASS_NAMES], rotation=45, ha="right")
    ax.set_yticks(range(7), [c.capitalize() for c in CLASS_NAMES])
    for i in range(7):
        for j in range(7):
            ax.text(j, i, int(counts.iat[i, j]), ha="center", va="center", fontsize=9)
    ax.set_xlabel("Predicted (top class, incl. uncertain ones)")
    ax.set_ylabel("Intended expression")
    ax.set_title(f"Live webcam tests: intended vs predicted ({len(logs)} trials)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "live_test_confusion.png", dpi=200)
    print("\nSaved results/tables/live_test_*.csv and results/figures/live_test_confusion.png")


if __name__ == "__main__":
    main()
