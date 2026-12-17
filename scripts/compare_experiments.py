"""
compare_experiments.py
----------------------
Phase 5: compare every Task 2 experiment against the baseline (validation set only).

Usage (from the project root, after copying the run folders into runs/):
    python scripts/compare_experiments.py
    python scripts/compare_experiments.py --runs-dir "G:/My Drive/PUSL3123_FER/runs"
    python scripts/compare_experiments.py --experiments baseline e2_dropout e3_augmentation e5_lr_schedule e6_width e7_depth final_no_dropout final_no_augmentation final_no_lr_schedule final_no_width final_no_depth final_model --prefix final
    python scripts/compare_experiments.py --experiments final_model final_no_dropout final_no_augmentation final_no_lr_schedule final_no_width final_no_depth --reference final_model --prefix loo

Outputs (prefix 'ablation' by default):
    results/tables/<prefix>_seed_metrics.csv     every run (experiment x seed)
    results/tables/<prefix>_summary.csv          mean/std per experiment, change vs baseline,
                                                 changed settings, overfitting indicators
    results/tables/<prefix>_per_class_f1.csv     mean per-class F1 per experiment
    results/tables/<prefix>_per_class_recall.csv mean per-class recall per experiment
    results/figures/<prefix>_macro_f1.png        bar chart vs baseline
    results/figures/<prefix>_accuracy.png        bar chart vs baseline
    results/figures/<prefix>_curves.png          validation macro-F1, loss and gap per epoch
    results/figures/<prefix>_per_class_f1_delta.png  per-class F1 change vs baseline

Test-set policy: only validation results are read; the test set is never used here.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EXPERIMENT_SEEDS, FIGURES_DIR, RUNS_DIR, TABLES_DIR, resolve_path  # noqa: E402
from src.plots import (plot_experiment_comparison, plot_experiment_curves,  # noqa: E402
                       plot_per_class_delta, save_figure)
from src.results import (config_differences, find_runs, load_history, load_run_config,  # noqa: E402
                         overfitting_table, per_class_comparison, run_metrics_table,
                         summarise_experiments)

DEFAULT_EXPERIMENTS = ["baseline", "e1_batchnorm", "e2_dropout", "e3_augmentation",
                       "e4_class_weights", "e5_lr_schedule", "e6_width", "e7_depth",]
IGNORED_SETTINGS = ("seed", "experiment_name", "description")


def collect_runs(runs_dir: Path, experiments: list) -> dict:
    """{experiment: [run folders]} for the configured seeds; warns about missing runs."""
    runs = {}
    for experiment in experiments:
        found = [d for d in find_runs(runs_dir, experiment)
                 if int(d.name.rsplit("seed", 1)[-1]) in EXPERIMENT_SEEDS]
        missing = sorted(set(EXPERIMENT_SEEDS) - {int(d.name.rsplit("seed", 1)[-1]) for d in found})
        if not found:
            print(f"  [SKIP] {experiment}: no finished runs")
            continue
        if missing:
            print(f"  [WARN] {experiment}: missing seeds {missing} (results use {len(found)} seed(s))")
        runs[experiment] = found
    return runs


def describe_changes(reference_run: Path, run: Path) -> str:
    """Human-readable list of settings that differ from the reference, e.g. 'model.batch_norm: False -> True'."""
    differences = config_differences([reference_run, run], ignore=IGNORED_SETTINGS)
    return "; ".join(f"{key}: {old} -> {new}" for key, (old, new) in differences.items()) or "(reference)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare experiments against the baseline.")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR), help="Folder containing the run folders")
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS,
                        help="Experiment names in display order (the reference must be included)")
    parser.add_argument("--reference", default="baseline", help="Experiment to compare against")
    parser.add_argument("--prefix", default="ablation", help="Prefix for output file names")
    args = parser.parse_args()

    runs_dir = resolve_path(args.runs_dir)
    print(f"Reading runs from {runs_dir}")
    runs = collect_runs(runs_dir, args.experiments)
    if args.reference not in runs:
        sys.exit(f"Reference experiment '{args.reference}' has no finished runs.")

    # ---- 1. Controlled-experiment checks ----
    print("\nControlled-experiment check")
    reference_run = runs[args.reference][0]
    changes = {}
    for experiment, run_dirs in runs.items():
        within = config_differences(run_dirs)
        status = "OK" if not within else f"[WARN] seeds differ in {list(within)}"
        changes[experiment] = describe_changes(reference_run, run_dirs[0])
        print(f"  {experiment:<18} seeds identical: {status:<4} | changed vs {args.reference}: "
              f"{changes[experiment]}")

    # ---- 2. Tables ----
    seed_table = pd.concat([run_metrics_table(r) for r in runs.values()], ignore_index=True)
    fingerprints = seed_table.groupby("experiment", sort=False)["split_fingerprint"].unique()
    print("\nData-split check")
    for experiment, values in fingerprints.items():
        print(f"  {experiment:<24} split fingerprint(s): {', '.join(values)}")
    if seed_table["split_fingerprint"].nunique() > 1:
        sys.exit("\n[STOP] These runs were trained on DIFFERENT data splits and cannot be compared.\n"
                 "Keep only runs made with the current splits/ files in the runs folder.")
    summary = summarise_experiments(seed_table, args.reference)

    overfit = {e: overfitting_table(r) for e, r in runs.items()}
    summary["min_val_loss_epoch_mean"] = [round(overfit[e]["min_val_loss_epoch"].mean(), 2) for e in summary.index]
    summary["final_gap_mean"] = [overfit[e]["gap_final"].mean().round(4) for e in summary.index]
    summary["description"] = [load_run_config(runs[e][0]).get("description", "") for e in summary.index]
    summary["changed_settings"] = [changes[e] for e in summary.index]

    per_class_f1 = per_class_comparison(runs, "f1")
    per_class_recall = per_class_comparison(runs, "recall")

    prefix = args.prefix
    seed_table.round(4).to_csv(TABLES_DIR / f"{prefix}_seed_metrics.csv", index=False)
    summary.to_csv(TABLES_DIR / f"{prefix}_summary.csv")
    per_class_f1.to_csv(TABLES_DIR / f"{prefix}_per_class_f1.csv", index_label="experiment")
    per_class_recall.to_csv(TABLES_DIR / f"{prefix}_per_class_recall.csv", index_label="experiment")

    # ---- 3. Figures ----
    figures = {
        f"{prefix}_macro_f1.png": plot_experiment_comparison(
            seed_table, args.reference, "val_macro_f1", "Validation macro-F1",
            "Validation macro-F1 per experiment (mean ± std over seeds)"),
        f"{prefix}_accuracy.png": plot_experiment_comparison(
            seed_table, args.reference, "val_accuracy", "Validation accuracy",
            "Validation accuracy per experiment (mean ± std over seeds)"),
        f"{prefix}_curves.png": plot_experiment_curves(
            {e: {int(d.name.rsplit("seed", 1)[-1]): load_history(d) for d in r} for e, r in runs.items()},
            args.reference),
    }
    others = [e for e in per_class_f1.index if e != args.reference]
    if others:
        delta = per_class_f1.loc[others] - per_class_f1.loc[args.reference]
        figures[f"{prefix}_per_class_f1_delta.png"] = plot_per_class_delta(
            delta, title=f"Change in per-class validation F1 vs {args.reference} (mean over seeds)")
    for filename, fig in figures.items():
        save_figure(fig, FIGURES_DIR / filename)
        plt.close(fig)

    # ---- 4. Console summary ----
    columns = ["n_seeds", "val_macro_f1_mean", "val_macro_f1_std", "delta_val_macro_f1",
               "clear_improvement", "val_accuracy_mean", "best_epoch_mean", "final_gap_mean"]
    print("\nSummary (validation, sorted by macro-F1):")
    print(summary[columns].sort_values("val_macro_f1_mean", ascending=False).to_string())
    print("\nPer-class F1 (mean over seeds):")
    print(per_class_f1.to_string())
    kept = summary.index[summary["clear_improvement"]].tolist()
    print(f"\nStrategies with a clear improvement over {args.reference} "
          f"(worst seed > best {args.reference} seed): {kept if kept else 'none'}")
    print(f"Tables saved to {TABLES_DIR}, figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()