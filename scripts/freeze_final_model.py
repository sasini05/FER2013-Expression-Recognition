"""
freeze_final_model.py
---------------------
Freeze the model selected in Stage 5C, BEFORE the test set is used (Phase 5 -> Phase 6).

It:
  1. copies the selected configuration's best.pt files from runs/ into models/,
  2. records their SHA-256 hashes,
  3. reads the validation scores and the temperature from the Stage 5C results,
  4. writes configs/deployment.yaml, which Phase 6 and the webcam app load,
  5. prints the evidence-log entry to paste into docs/evidence_log.md.

Usage (from the project root, with the C3 runs downloaded into runs/):
    python scripts/freeze_final_model.py

Nothing here reads the test set.
"""

import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, RUNS_DIR, TABLES_DIR, resolve_path  # noqa: E402
from src.dataset import split_fingerprint  # noqa: E402
from src.deployment import DEPLOYMENT_YAML, sha256_of_file  # noqa: E402
from src.utils import ensure_dir, load_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the selected final model.")
    parser.add_argument("--experiment", default="c3_vggbn_robust_aug")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--option", default="ensemble", choices=["single", "ensemble"])
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--fallback", default="final_no_dropout")
    parser.add_argument("--force", action="store_true", help="overwrite an existing deployment.yaml")
    args = parser.parse_args()

    runs_dir = resolve_path(args.runs_dir)
    if DEPLOYMENT_YAML.exists() and not args.force:
        sys.exit(f"[STOP] {DEPLOYMENT_YAML.name} already exists. The model is frozen; "
                 "use --force only to repair a mistake, and record it in the evidence log.")

    # ---- validation results and temperature from Stage 5C (scripts/inference_options.py)
    options = pd.read_csv(TABLES_DIR / "stage5c_inference_options.csv")
    row = options[(options["experiment"] == args.experiment) & (options["option"] == args.option)]
    if len(row) != 1:
        sys.exit(f"[STOP] No '{args.option}' row for {args.experiment} in stage5c_inference_options.csv")
    row = row.iloc[0]
    temperatures = load_json(TABLES_DIR / "stage5c_temperatures.json")
    temp_key = f"{args.experiment}/{args.option}"
    if temp_key not in temperatures:
        sys.exit(f"[STOP] Temperature '{temp_key}' not found in stage5c_temperatures.json")
    temperature = float(temperatures[temp_key])

    # ---- copy checkpoints and hash them
    ensure_dir(MODELS_DIR)
    checkpoints = []
    for seed in args.seeds:
        source = runs_dir / f"{args.experiment}_seed{seed}" / "best.pt"
        if not source.exists():
            sys.exit(f"[STOP] {source} not found - download the run folders into runs/ first.")
        target = MODELS_DIR / f"{args.experiment}_seed{seed}.pt"
        source_hash = sha256_of_file(source)
        if target.exists() and sha256_of_file(target) != source_hash and not args.force:
            sys.exit(f"[STOP] {target.name} exists with different content; not overwriting.")
        if not target.exists() or sha256_of_file(target) != source_hash:
            shutil.copy2(source, target)
        checkpoints.append({"seed": seed, "path": target.relative_to(PROJECT_ROOT).as_posix(),
                            "sha256": sha256_of_file(target)})
        print(f"  {target.name}  {checkpoints[-1]['sha256']}")

    run_cfg = runs_dir / f"{args.experiment}_seed{args.seeds[0]}" / "environment.json"
    fingerprint = load_json(run_cfg)["split_fingerprint"] if run_cfg.exists() else split_fingerprint()
    deployment = {
        "experiment": args.experiment,
        "config": f"configs/{args.experiment}.yaml",
        "inference_option": args.option,
        "flip_averaging": False,
        "checkpoints": checkpoints if args.option == "ensemble" else checkpoints[:1],
        "temperature": round(temperature, 3),
        "validation": {"macro_f1": round(float(row["macro_f1_mean"]), 4),
                       "accuracy": round(float(row["accuracy_mean"]), 4)},
        "split_fingerprint": fingerprint,
        "frozen_on": date.today().isoformat(),
        "fallback": args.fallback,
        "class_names": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
    }
    with open(DEPLOYMENT_YAML, "w", encoding="utf-8") as handle:
        handle.write("# Frozen final model - written by scripts/freeze_final_model.py. Do not edit by hand.\n")
        yaml.safe_dump(deployment, handle, sort_keys=False)

    print(f"\nWrote {DEPLOYMENT_YAML.relative_to(PROJECT_ROOT)}")
    print("\nEvidence-log entry (paste into docs/evidence_log.md):\n")
    lines = "; ".join(f"seed{c['seed']} {c['sha256']}" for c in checkpoints)
    print(f"> {date.today().isoformat()} - Final model frozen before any test use: {args.experiment}, "
          f"option {args.option} ({len(deployment['checkpoints'])} checkpoints), validation macro-F1 "
          f"{deployment['validation']['macro_f1']}, accuracy {deployment['validation']['accuracy']}, "
          f"temperature {deployment['temperature']}, split {fingerprint}. SHA-256: {lines}. "
          f"Fallback: {args.fallback} (tag v2-model-selected). configs/deployment.yaml committed; tag v3-final-model.")


if __name__ == "__main__":
    main()
