"""
verify_frozen_model.py
----------------------
Checks run right after freezing, BEFORE the test set is used (validation set only).

  1. Integrity: every checkpoint in configs/deployment.yaml exists and matches its SHA-256.
  2. Reproduction: loaded from models/ the way the app will load it, the final model gives the
     recorded validation macro-F1 and accuracy.
  3. Resize parity for the webcam app: training used PIL (torchvision Resize, bilinear with
     antialiasing). Validation faces are enlarged to 144x144, as a webcam face crop would be,
     then shrunk back to 48x48 with PIL and with OpenCV. The OpenCV method whose predictions
     agree best with PIL is the one the app should use.

Usage (from the project root):
    python scripts/verify_frozen_model.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_DATA_DIR, IMAGE_SIZE, TABLES_DIR, resolve_path  # noqa: E402
from src.dataset import load_norm_stats, load_split_df, split_fingerprint  # noqa: E402
from src.deployment import (deployed_probs, load_deployment, load_ensemble,  # noqa: E402
                            predict_probs_per_model, preprocess_gray, verify_checkpoints)
from src.evaluation import load_gray_images  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.utils import ensure_dir, get_device  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the frozen final model (validation only).")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--crop-size", type=int, default=144, help="simulated webcam face-crop size")
    args = parser.parse_args()

    deployment = load_deployment()
    device = get_device()
    print(f"Final model: {deployment['experiment']} ({deployment['inference_option']}, "
          f"{len(deployment['checkpoints'])} checkpoint(s)) | device {device}")

    # 1. integrity -----------------------------------------------------------
    print("\n1. Checkpoint integrity")
    for path, expected, actual, ok in verify_checkpoints(deployment):
        print(f"  {'OK  ' if ok else 'FAIL'} {path}")
    if split_fingerprint() != deployment["split_fingerprint"]:
        sys.exit(f"[STOP] Split fingerprint {split_fingerprint()} differs from the frozen "
                 f"{deployment['split_fingerprint']}.")
    models = load_ensemble(deployment, device)          # stops on any hash mismatch

    # 2. reproduction --------------------------------------------------------
    print("\n2. Validation result from the frozen files")
    mean, std = load_norm_stats()
    val = load_split_df("val")
    images = load_gray_images(val["path"], resolve_path(args.data_dir))
    y = val["label_idx"].to_numpy()
    per_model = predict_probs_per_model(models, preprocess_gray(images, mean, std), device)
    probs = deployed_probs(deployment, per_model)
    m = compute_metrics(y, probs.argmax(1))
    rec = deployment["validation"]
    ok_f1 = abs(m["macro_f1"] - rec["macro_f1"]) < 5e-4
    ok_acc = abs(m["accuracy"] - rec["accuracy"]) < 5e-4
    print(f"  macro-F1 {m['macro_f1']:.4f} (recorded {rec['macro_f1']}) {'OK' if ok_f1 else 'MISMATCH'}")
    print(f"  accuracy {m['accuracy']:.4f} (recorded {rec['accuracy']}) {'OK' if ok_acc else 'MISMATCH'}")

    # 3. resize parity -------------------------------------------------------
    print(f"\n3. Resize parity (faces enlarged to {args.crop_size}x{args.crop_size}, shrunk back to 48x48)")
    import cv2
    big = [np.asarray(Image.fromarray(img).resize((args.crop_size, args.crop_size), Image.BICUBIC))
           for img in images]
    pil_resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))      # the training/evaluation transform
    variants = {
        "PIL (training transform)": np.stack([np.asarray(pil_resize(Image.fromarray(b))) for b in big]),
        "OpenCV INTER_AREA": np.stack([cv2.resize(b, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
                                       for b in big]),
        "OpenCV INTER_LINEAR": np.stack([cv2.resize(b, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
                                         for b in big]),
    }
    rows, reference = [], None
    for name, arr in variants.items():
        pred = deployed_probs(deployment, predict_probs_per_model(models, preprocess_gray(arr, mean, std),
                                                                  device)).argmax(1)
        if reference is None:
            reference = pred
        mm = compute_metrics(y, pred)
        rows.append({"resize": name, "macro_f1": round(mm["macro_f1"], 4), "accuracy": round(mm["accuracy"], 4),
                     "agreement_with_PIL": round(float((pred == reference).mean()), 4)})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    ensure_dir(TABLES_DIR)
    table.to_csv(TABLES_DIR / "frozen_model_resize_parity.csv", index=False)
    best = table.iloc[1:].sort_values("agreement_with_PIL", ascending=False).iloc[0]["resize"]
    print(f"\n  Use {best} in the webcam app (closest to the training preprocessing).")

    if not (ok_f1 and ok_acc):
        sys.exit("\n[STOP] The frozen model does not reproduce its validation result - do not run Phase 6.")
    print("\nAll checks passed: the frozen model is ready for the one-time test evaluation.")


if __name__ == "__main__":
    main()
