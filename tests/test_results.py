"""
test_results.py
---------------
Tests for src/results.py using small fake run folders (no training needed).

Run from the project root:
    python -m pytest -q
"""

import pandas as pd
import yaml

from src.config import CLASS_NAMES
from src.results import (config_differences, find_runs, representative_seed, run_metrics_table,
                         summarise_seeds)
from src.utils import save_json


def make_fake_run(runs_dir, name, seed, macro_f1, learning_rate=0.001):
    """Create the minimal files that src/results.py reads for one run."""
    run_dir = runs_dir / f"{name}_seed{seed}"
    run_dir.mkdir(parents=True)
    val = {"accuracy": macro_f1 + 0.05, "macro_precision": macro_f1, "macro_recall": macro_f1,
           "macro_f1": macro_f1, "weighted_f1": macro_f1, "loss": 1.0}
    save_json({"experiment_name": name, "seed": seed, "best_epoch": 10, "epochs_trained": 40,
               "num_parameters": 1000, "training_minutes": 2.0, "val": val,
               "train_at_best_epoch": {"loss": 0.5, "accuracy": 0.8},
               "generalisation_gap_accuracy": 0.8 - val["accuracy"]}, run_dir / "metrics.json")
    config = {"experiment_name": name, "seed": seed, "training": {"learning_rate": learning_rate}}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    pd.DataFrame({"class": CLASS_NAMES, "precision": 0.5, "recall": 0.5, "f1": 0.5,
                  "support": 10}).to_csv(run_dir / "per_class_metrics.csv", index=False)
    return run_dir


def test_find_runs_matches_exact_experiment_and_skips_unfinished(tmp_path):
    make_fake_run(tmp_path, "baseline", 43, 0.50)
    make_fake_run(tmp_path, "baseline", 42, 0.52)
    make_fake_run(tmp_path, "baseline_extra", 42, 0.60)      # different experiment
    (tmp_path / "baseline_seed44").mkdir()                   # unfinished: no metrics.json
    runs = find_runs(tmp_path, "baseline")
    assert [r.name for r in runs] == ["baseline_seed42", "baseline_seed43"]


def test_summary_and_representative_seed(tmp_path):
    for seed, f1 in [(42, 0.50), (43, 0.56), (44, 0.53)]:
        make_fake_run(tmp_path, "baseline", seed, f1)
    table = run_metrics_table(find_runs(tmp_path, "baseline"))
    summary = summarise_seeds(table)
    assert summary.loc["val_macro_f1", "mean"] == round((0.50 + 0.56 + 0.53) / 3, 4)
    assert summary.loc["val_macro_f1", "n_seeds"] == 3
    assert representative_seed(table) == 44                   # closest to the median (0.53)


def test_config_differences(tmp_path):
    a = make_fake_run(tmp_path, "baseline", 42, 0.5)
    b = make_fake_run(tmp_path, "baseline", 43, 0.5)
    c = make_fake_run(tmp_path, "lr_test", 42, 0.5, learning_rate=0.01)
    assert config_differences([a, b]) == {}                   # seeds of one experiment: identical
    assert "training.learning_rate" in config_differences([a, c])



def test_summarise_experiments_clear_improvement_rule(tmp_path):
    from src.results import summarise_experiments
    for seed, f1 in [(42, 0.50), (43, 0.51), (44, 0.52)]:
        make_fake_run(tmp_path, "baseline", seed, f1)
    for seed, f1 in [(42, 0.53), (43, 0.54), (44, 0.55)]:      # every seed beats every baseline seed
        make_fake_run(tmp_path, "better", seed, f1)
    for seed, f1 in [(42, 0.51), (43, 0.56), (44, 0.57)]:      # higher mean, but ranges overlap
        make_fake_run(tmp_path, "noisy", seed, f1)
    table = pd.concat([run_metrics_table(find_runs(tmp_path, name))
                       for name in ["baseline", "better", "noisy"]], ignore_index=True)
    summary = summarise_experiments(table, reference="baseline")
    assert list(summary.index) == ["baseline", "better", "noisy"]
    assert summary.loc["better", "delta_val_macro_f1"] == 0.03
    assert bool(summary.loc["better", "clear_improvement"]) is True
    assert bool(summary.loc["noisy", "clear_improvement"]) is False
    assert bool(summary.loc["baseline", "clear_improvement"]) is False