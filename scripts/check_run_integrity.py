"""
check_run_integrity.py
----------------------
Checks that every run folder was written by ONE training session only.

Why: if two Colab sessions train the same run (same config + seed) at the same
time, both write into the same Drive folder. The last writer wins file by file,
so history.csv, best.pt and metrics.json can end up coming from different
sessions. This script detects that.

Checks per run folder:
  1. metrics.json exists (run finished)
  2. no Google Drive duplicate files such as "history (1).csv"
  3. history.csv has consecutive epochs 1..N and N == metrics.json epochs_trained
  4. metrics.json best_epoch == epoch with the highest val_macro_f1 in history.csv
  5. best.pt epoch, seed and experiment name match metrics.json / folder name
  6. best.pt val_macro_f1 == history.csv val_macro_f1 at the best epoch
  7. metrics.json val macro_f1 matches best.pt val_macro_f1 (tolerance 0.002)
  8. split fingerprint in environment.json == expected value

Usage (from the project root; reads only, never changes or deletes anything):
    python scripts/check_run_integrity.py --runs-dir "G:/My Drive/PUSL3123_FER/runs" --prefix final_
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import torch

EXPECTED_FINGERPRINT = "7dee3c10197f"
DUPLICATE_PATTERN = re.compile(r" \(\d+\)\.")   # e.g. "history (1).csv"


def check_run(run_dir: Path, expected_fingerprint: str = EXPECTED_FINGERPRINT) -> list:
    """Return a list of problems found in one run folder (empty list = OK)."""
    problems = []

    duplicates = [f.name for f in run_dir.iterdir() if DUPLICATE_PATTERN.search(f.name)]
    if duplicates:
        problems.append(f"Drive duplicate files: {duplicates}")

    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return problems + ["no metrics.json (run not finished)"]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # History: consecutive epochs, consistent length, best epoch
    history = pd.read_csv(run_dir / "history.csv")
    epochs = history["epoch"].tolist()
    if epochs != list(range(1, len(epochs) + 1)):
        problems.append(f"history.csv epochs not consecutive: {epochs[:5]}...")
    if len(history) != metrics["epochs_trained"]:
        problems.append(f"history.csv has {len(history)} rows, metrics.json says "
                        f"{metrics['epochs_trained']} epochs")
    history_best = int(history.loc[history["val_macro_f1"].idxmax(), "epoch"])
    if history_best != metrics["best_epoch"]:
        problems.append(f"best epoch: history.csv {history_best} vs metrics.json {metrics['best_epoch']}")

    # Checkpoint: must describe the same epoch, seed and experiment
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    expected_name = f"{checkpoint['experiment_name']}_seed{checkpoint['seed']}"
    if expected_name != run_dir.name:
        problems.append(f"best.pt belongs to {expected_name}")
    if checkpoint["epoch"] != metrics["best_epoch"]:
        problems.append(f"best.pt epoch {checkpoint['epoch']} vs metrics.json best_epoch {metrics['best_epoch']}")
    row = history[history["epoch"] == checkpoint["epoch"]]
    if row.empty or abs(row["val_macro_f1"].iloc[0] - checkpoint["val_macro_f1"]) > 1e-6:
        problems.append("best.pt val_macro_f1 does not match history.csv at its epoch")
    if abs(metrics["val"]["macro_f1"] - checkpoint["val_macro_f1"]) > 0.002:
        problems.append(f"metrics.json macro_f1 {metrics['val']['macro_f1']:.4f} vs "
                        f"best.pt {checkpoint['val_macro_f1']:.4f}")

    env_path = run_dir / "environment.json"
    if env_path.exists():
        fingerprint = json.loads(env_path.read_text(encoding="utf-8")).get("split_fingerprint")
        if fingerprint != expected_fingerprint:
            problems.append(f"split fingerprint {fingerprint} (expected {expected_fingerprint})")
    else:
        problems.append("no environment.json")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect run folders written by more than one session.")
    parser.add_argument("--runs-dir", required=True, help="Folder that contains the run folders")
    parser.add_argument("--prefix", default="final_", help="Only check run folders starting with this")
    parser.add_argument("--fingerprint", default=EXPECTED_FINGERPRINT, help="Expected split fingerprint")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    run_dirs = sorted(d for d in runs_dir.iterdir() if d.is_dir() and d.name.startswith(args.prefix))
    if not run_dirs:
        sys.exit(f"No run folders starting with '{args.prefix}' in {runs_dir}")

    bad = []
    for run_dir in run_dirs:
        try:
            problems = check_run(run_dir, args.fingerprint)
        except Exception as error:          # unreadable or half-written file
            problems = [f"could not read files: {error}"]
        status = "OK " if not problems else "BAD"
        print(f"[{status}] {run_dir.name}")
        for problem in problems:
            print(f"        - {problem}")
        if problems:
            bad.append(run_dir.name)

    print(f"\nChecked {len(run_dirs)} run folders: {len(run_dirs) - len(bad)} OK, {len(bad)} BAD")
    if bad:
        print("Re-run these (move each whole folder out of runs/ first):")
        for name in bad:
            print(f"    {name}")


if __name__ == "__main__":
    main()
