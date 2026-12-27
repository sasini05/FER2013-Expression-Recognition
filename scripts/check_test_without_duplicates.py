# Developed with assistance from Claude (Anthropic); reviewed, run and verified by the team.
# See docs/ai_use_log.md for details of AI use.

"""
check_test_without_duplicates.py
--------------------------------
Extra check on the SAVED test predictions. No model is loaded and nothing is tuned.

  1. Confidence intervals and McNemar test again, without the test images that are
     exact copies of images in the training folder.
  2. Mean confidence against precision for each predicted class.

Needs:  results/tables/test_predictions_final.csv and test_duplicates.csv
Writes: results/tables/test_without_duplicates.csv and test_confidence_per_class.csv

Usage (from the project folder):
    python scripts/check_test_without_duplicates.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, CLASS_TO_IDX, TABLES_DIR  # noqa: E402
from src.evaluation import bootstrap_ci, mcnemar_exact  # noqa: E402


def main() -> None:
    pred = pd.read_csv(TABLES_DIR / "test_predictions_final.csv")
    dup = pd.read_csv(TABLES_DIR / "test_duplicates.csv")[["path", "exact_duplicate"]]
    data = pred.merge(dup, on="path", validate="one_to_one")
    if len(data) != len(pred):
        sys.exit("[STOP] The two tables do not list the same test images.")

    rows = []
    for subset, part in [("all test images", data), ("without exact copies", data[~data["exact_duplicate"]])]:
        y = part["true_label"].map(CLASS_TO_IDX).to_numpy()
        base = part["baseline_pred_label"].map(CLASS_TO_IDX).to_numpy()
        final = part["pred_label"].map(CLASS_TO_IDX).to_numpy()
        mc = mcnemar_exact(y, base, final)
        for (model, metric), (value, low, high) in bootstrap_ci(y, {"baseline_seed43": base, "final": final}).items():
            rows.append({"subset": subset, "n_images": len(part), "model": model, "metric": metric,
                         "value": value, "ci_low": low, "ci_high": high,
                         "errors_introduced": mc["a_right_b_wrong"], "errors_corrected": mc["a_wrong_b_right"],
                         "mcnemar_p": mc["p_value"]})
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "test_without_duplicates.csv", index=False)
    print(table.to_string(index=False))

    data["correct"] = data["true_label"] == data["pred_label"]
    by_class = data.groupby("pred_label").agg(
        predictions=("correct", "size"), mean_confidence=("confidence", "mean"), precision=("correct", "mean"))
    by_class = by_class.loc[CLASS_NAMES]
    by_class["difference"] = by_class["mean_confidence"] - by_class["precision"]
    by_class.round(6).to_csv(TABLES_DIR / "test_confidence_per_class.csv", index_label="predicted_class")
    print("\nConfidence per predicted class")
    print(by_class.round(3).to_string())


if __name__ == "__main__":
    main()
