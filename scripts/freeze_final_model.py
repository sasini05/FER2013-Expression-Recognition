import argparse
import shutil
import sys
from datetime import date
from pathlib import Path
import pandas as pd
import yaml


PROJECT_ROOT= Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, RUNS_DIR, TABLES_DIR, resolve_path, CLASS_NAMES
from src.dataset import split_fingerprint
from src.deployment import DEPLOYMENT_YAML, sha256_of_file
from src.utils import ensure_dir, load_json

def main()-> None:
    parser= argparse.ArgumentParser(description="Freeze selected final model")
    parser.add_argument("--experiment", default="c3_vggbn_robust_aug")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    parser.add_argument("--option", default="ensemble", choices=["single", "ensemble"])
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--fallback", default="final_no_dropout")
    parser.add_argument("--force", action="store_true", help="overwrite an existing deployment.yaml")
    args= parser.parse_args()

    runs_dir=resolve_path(args.runs_dir)
    if DEPLOYMENT_YAML.exists() and not args.force:
        sys.exit(f"[STOP] {DEPLOYMENT_YAML.name} already exists. The model is frozen"
                  "use --force only to repair a mistake, and record it in the evidence log.")

    options= pd.read_csv(TABLES_DIR/"stage5c_inference_options.csv")
    row= options[(options["experiment"] == args.experiment) & (options["option"] == args.option)]
    if len(row) !=1:
        sys.exit(f"[STOP] No '{args.option} row for {args.experiment} in stage5c_inference_options.csv")
    row = row.iloc[0]
    temperatures=load_json(TABLES_DIR/"stage5c_temperatures.json")
    temp_key= f"{args.experiment}/{args.option}"
    if temp_key not in temperatures:
        sys.exit(f"[STOP] Temperature '{temp_key}' not found in stage5c_temperatures.json")
    temperature = float(temperatures[temp_key])


    ensure_dir(MODELS_DIR)
    checkpoints=[]
    for s in args.seeds:
        src= runs_dir/f"{args.experiment}_seed{s}" /"best.pt"
        if not src.exists():
            sys.exit(f"[STOP] {src} not found -  download run/ first")
        target= MODELS_DIR/ f"{args.experiment}_seed{s}.pt"
        src_hash= sha256_of_file(src)
        if target.exists() and sha256_of_file(target) != src_hash and not args.force:
            sys.exit(f"[STOP] {target.name} exists with different content, not overwritting")
        if not target.exists() or sha256_of_file(target) != src_hash:
            shutil.copy2(src, target)
        checkpoints.append({"seed": s, "path": target.relative_to(PROJECT_ROOT).as_posix(),
                            "sha256": sha256_of_file(target) })
        print(f"  {target.name}{checkpoints[-1]['sha256']}")

    run_cfg= runs_dir/f"{args.experiment}_seed{args.seeds[0]}" /"environment.json"
    fingerprint= load_json(run_cfg)["split_fingerprint"] if run_cfg.exists() else split_fingerprint()
    deployment= {"experiment": args.experiment, "config": f"configs/{args.experiment}.yaml", "inference_option": args.option, "flip_averaging": False,
                 "checkpoints": checkpoints if args.option == "ensemble" else checkpoints[:1], "temperature": round(temperature,3), 
                 "validation": {"macro_f1": round(float(row["macro_f1_mean"]), 4),
                                "accuracy": round (float(row["accuracy_mean"]), 4)},
                "split_fingerprint": fingerprint, "frozen_on": date.today().isoformat(),
                "fallback": args.fallback, "class_names": list(CLASS_NAMES),
                }

    with open(DEPLOYMENT_YAML, "w", encoding="utf-8") as handle:
        handle.write("# Frozen final model- written by scripts/freeze_final_model.py  (DO NOT EDIT MANUALLY)\n")
        yaml.safe_dump(deployment, handle, sort_keys=False)

    print(f"\nWrote {DEPLOYMENT_YAML.relative_to(PROJECT_ROOT)}")
    lines= "; ".join(f"seed{c['seed']} {c['sha256']}" for c in checkpoints)
    print(f"> {date.today().isoformat()} - FInal model frozen before any test: {args.experiment}, "
          f"option {args.option} ({len(deployment['checkpoints'])} checkpoints), validation macro-F1 "
          f"{deployment['validation']['macro_f1']}, accuracy {deployment['validation']['accuracy']}, "
          f"temperature {deployment['temperature']}, split {fingerprint}. SHA-256: {lines} "
          f"Fallback: {args.fallback} (tag v2-model-selected)  configs/deployment.yaml committed; tag v3-final-model"

          )

if __name__ == "__main__":
    main()

