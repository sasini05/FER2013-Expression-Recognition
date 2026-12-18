"""
inference_options.py
--------------------
Stage 5C: measure the inference-time options on the VALIDATION set, for trained runs.

For each experiment (all its seeds) this reports:
    single           each seed on its own (must reproduce metrics.json - checked)
    single+flip      each seed with flip averaging
    ensemble         the seeds' probabilities averaged (one value)
    ensemble+flip    ensemble with flip averaging
together with accuracy, macro-F1, calibration error (ECE) before/after temperature
scaling, and the fitted temperature. Temperature scaling never changes predictions.

Usage (from the project root, after downloading the runs into runs/):
    python scripts/inference_options.py --experiments final_no_dropout c0_vggbn
    python scripts/inference_options.py --experiments final_no_dropout c0_vggbn c1_vggbn_head_dropout \
        c2_vggbn_sqrt_weights c3_vggbn_robust_aug --prefix stage5c

Outputs:
    results/tables/<prefix>_inference_options.csv   one row per experiment x option
    results/tables/<prefix>_temperatures.json        fitted temperatures (for the webcam app)

Test-set policy: only the validation set is used. Runs on CPU (a few minutes).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_DATA_DIR, EXPERIMENT_SEEDS, RUNS_DIR, TABLES_DIR, resolve_path  # noqa: E402
from src.dataset import create_val_loader, split_fingerprint  # noqa: E402
from src.inference import (apply_temperature, expected_calibration_error,  # noqa: E402
                           fit_temperature, predict_probs)
from src.metrics import compute_metrics  # noqa: E402
from src.models import load_model_from_checkpoint  # noqa: E402
from src.utils import ensure_dir, get_device  # noqa: E402


def score(prob, y_true) -> dict:
    """Accuracy, macro-F1 and calibration (before and after temperature scaling)."""
    metrics = compute_metrics(y_true, prob.argmax(axis=1))
    temperature = fit_temperature(prob, y_true)
    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "ece": expected_calibration_error(prob, y_true),
        "temperature": temperature,
        "ece_after_temperature": expected_calibration_error(apply_temperature(prob, temperature), y_true),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only inference options (Stage 5C).")
    parser.add_argument("--experiments", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=EXPERIMENT_SEEDS)
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--prefix", default="stage5c")
    args = parser.parse_args()

    runs_dir = resolve_path(args.runs_dir)
    device = get_device()
    print(f"Reading runs from {runs_dir} | device {device} | split {split_fingerprint()}")
    val_loader = create_val_loader({"data_dir": args.data_dir, "batch_size": 256, "num_workers": 0})

    rows, temperatures = [], {}
    for experiment in args.experiments:
        seed_probs = {False: [], True: []}
        single = {False: [], True: []}
        for seed in args.seeds:
            run_dir = runs_dir / f"{experiment}_seed{seed}"
            if not (run_dir / "metrics.json").exists():
                sys.exit(f"[STOP] {run_dir.name} is missing or unfinished.")
            recorded = json.loads((run_dir / "metrics.json").read_text())["val"]["macro_f1"]
            model, _ = load_model_from_checkpoint(run_dir / "best.pt", device)
            for flip in (False, True):
                prob, y_true = predict_probs(model, val_loader, device, flip=flip)
                seed_probs[flip].append(prob)
                single[flip].append({"seed": seed, **score(prob, y_true)})
            # Sanity check: the plain prediction must reproduce the training-time result
            if abs(single[False][-1]["macro_f1"] - recorded) > 1e-4:
                sys.exit(f"[STOP] {run_dir.name}: macro-F1 {single[False][-1]['macro_f1']:.4f} "
                         f"does not match metrics.json {recorded:.4f}.")
            print(f"  {run_dir.name}: macro-F1 {single[False][-1]['macro_f1']:.4f} "
                  f"(flip {single[True][-1]['macro_f1']:.4f}) - matches metrics.json")

        for flip in (False, True):
            table = pd.DataFrame(single[flip])
            rows.append({
                "experiment": experiment, "option": "single+flip" if flip else "single",
                "n_models": 1, "seeds": " ".join(map(str, table["seed"])),
                "macro_f1_mean": table["macro_f1"].mean(), "macro_f1_std": table["macro_f1"].std(),
                "macro_f1_min": table["macro_f1"].min(), "macro_f1_max": table["macro_f1"].max(),
                "accuracy_mean": table["accuracy"].mean(), "ece_mean": table["ece"].mean(),
                "temperature": " ".join(f"{t:.3f}" for t in table["temperature"]),
                "ece_after_temperature_mean": table["ece_after_temperature"].mean(),
            })
            ens = score(np.mean(seed_probs[flip], axis=0), y_true)
            name = "ensemble+flip" if flip else "ensemble"
            rows.append({
                "experiment": experiment, "option": name, "n_models": len(args.seeds),
                "seeds": " ".join(map(str, args.seeds)),
                "macro_f1_mean": ens["macro_f1"], "macro_f1_std": np.nan,
                "macro_f1_min": ens["macro_f1"], "macro_f1_max": ens["macro_f1"],
                "accuracy_mean": ens["accuracy"], "ece_mean": ens["ece"],
                "temperature": f"{ens['temperature']:.3f}",
                "ece_after_temperature_mean": ens["ece_after_temperature"],
            })
            temperatures[f"{experiment}/{name}"] = ens["temperature"]
            for row in single[flip]:
                temperatures[f"{experiment}/seed{row['seed']}/{'single+flip' if flip else 'single'}"] = row["temperature"]

    result = pd.DataFrame(rows).round(4)
    ensure_dir(TABLES_DIR)
    result.to_csv(TABLES_DIR / f"{args.prefix}_inference_options.csv", index=False)
    (TABLES_DIR / f"{args.prefix}_temperatures.json").write_text(json.dumps(temperatures, indent=2))

    pd.set_option("display.width", 220)
    print("\nInference options (validation):")
    print(result.drop(columns=["temperature"]).to_string(index=False))
    print(f"\nSaved results/tables/{args.prefix}_inference_options.csv and {args.prefix}_temperatures.json")


if __name__ == "__main__":
    main()
