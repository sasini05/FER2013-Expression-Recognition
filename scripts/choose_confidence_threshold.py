#chose the webcam app uncertain threshold

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIGS_DIR, DEFAULT_DATA_DIR, TABLES_DIR,resolve_path
from src.dataset import load_norm_stats, load_split_df
from src.deployment import (deployed_probs, load_deployment, load_ensemble, predict_probs_per_model, preprocess_gray)
from src.evaluation import load_gray_images
from src.utils import ensure_dir, get_device

THRESHOLDS=np.round(np.arange(0.30,0.951, 0.05), 2)

def threshold_table(confidence:np.ndarray, correct:np.ndarray)-> pd.DataFrame:
    rows=[]
    for t in THRESHOLDS:
        shown= confidence>=t
        rows.append({"threshold": float(t), "coverage": float(shown.mean()), 
        "accuracy_of_shown": float(correct[shown].mean()) if shown.any() 
        else float("nan")})

    return pd.DataFrame(rows)

def choose_threshold(table:pd.DataFrame, target:float)-> float:
    ok= table[table["accuracy_of_shown"] >= target]
    return float(ok["threshold"].min()) if len(ok) else float(table["threshold"].max())


def main() -> None:
    parser=argparse.ArgumentParser(description="Choose app's threshold on validation")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--target", type=float, default=0.80, help="required accuracy of shown labels")
    args=parser.parse_args()

    deployment=load_deployment()
    device= get_device()
    models= load_ensemble(deployment, device)
    mean, std = load_norm_stats()
    val= load_split_df("val")
    images= load_gray_images(val["path"], resolve_path(args.data_dir))
    probs= deployed_probs(deployment, predict_probs_per_model(models, preprocess_gray(images, mean, std), device))
    y= val['label_idx'].to_numpy()

    table= threshold_table(probs.max(1), probs.argmax(1)==y)
    threshold= choose_threshold(table, args.target)
    ensure_dir(TABLES_DIR)
    table.round(4).to_csv(TABLES_DIR/"app_threshold_validation.csv", index=False)
    print(table.round(3).to_string(index=False))

  
    chosen= table[table["threshold"]==threshold].iloc[0]
    if not (chosen["accuracy_of_shown"] >= args.target):
        print(f"\n[WARNING] No threshold reaches {args.target:.0%} accuracy on validation using threshold"
        " Check frozen model before using the setting")

    print(f"\nChosen threshold {threshold} : labels shown for {chosen['coverage']:.1%} of validationfaces "
          f"{chosen['accuracy_of_shown']:.1%} of those correct (target {args.target:.0%})")

    settings = {"uncertain_threshold": threshold, "crop_margin": 0.10, "smoothing_frames": 8, "min_face_size": 60, "max_faces": 3, "chosen_on": "validationn set, frozen final model",
                "rule": f"lowest threshold with >= {args.target:.0%} accuracy of shown labels",
                "validation_coverage": round(float(chosen["coverage"]),4), "validation_accuracy_of_shown": round(float(chosen["accuracy_of_shown"]), 4)}

    with open(CONFIGS_DIR/"app.yaml", "w", encoding="utf-8") as handle:
        handle.write("# Webacam app settings-written by scripts/choose_confidence_threshold.py (validation only)\n")
        yaml.safe_dump(settings, handle, sort_keys=False)
    print("Wrote configs.app.yaml")


if __name__=="__main__":
    main()