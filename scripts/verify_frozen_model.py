# check run after freezing and before test set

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

from src.config import DEFAULT_DATA_DIR, IMAGE_SIZE, TABLES_DIR, resolve_path
from src.dataset import load_norm_stats, load_split_df, split_fingerprint
from src.deployment import (deployed_probs, load_deployment, load_ensemble,predict_probs_per_model, preprocess_gray,
                            verify_checkpoints)
from src.evaluation import load_gray_images
from src.metrics import compute_metrics
from src.utils import ensure_dir, get_device

def main() -> None:
    parser= argparse.ArgumentParser(description="Verify frozen final model")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--crop-size", type=int, default=144, help="simulated webcam face crop size")
    args= parser.parse_args()

    deployment=load_deployment()
    device=get_device()

    print(f"Final model: {deployment['experiment']} ({deployment['inference_option']}, "
          f"{len(deployment['checkpoints'])} checkpoints) | device {device} ")

    print("\n1. Ckeckpoint integrity")
    for path, expected, actual, ok in verify_checkpoints(deployment):
        print(f" {'OK ' if ok else 'FAIL'} {path}")
    if split_fingerprint() != deployment["split_fingerprint"]:
        sys.exit(f"[STOP] split fingerprint {split_fingerprint()} differs from frozen "
                 f"{deployment['split_fingerprint']}")
    models=load_ensemble(deployment, device)


    print("\n2. Validation result from frozen files")
    mean, std= load_norm_stats()
    val= load_split_df("val")
    images= load_gray_images(val["path"], resolve_path(args.data_dir))
    y= val["label_idx"].to_numpy()
    per_model=predict_probs_per_model(models, preprocess_gray(images, mean, std), device)
    probs= deployed_probs(deployment, per_model)
    m=compute_metrics(y, probs.argmax(1))
    rec= deployment["validation"]
    ok_f1= abs(m["macro_f1"]- rec["macro_f1"]) < 5e-4
    ok_acc= abs(m["accuracy"]- rec["accuracy"]) < 5e-4

    print(f"    macro-f1 {m['macro_f1']:.4f} (recorded {rec['macro_f1']}) {'OK' if ok_f1 else 'MISMATCH'}")
    print(f"    accuracy {m['accuracy']:.4f} (recorded {rec['accuracy']}) {'OK' if ok_acc else 'MISMATCH'}")


    print(f"\n3. Resize parity (faces enlarged to {args.crop_size}X{args.crop_size}, shrunk back to 48X48) ")
    import cv2

    big= [np.asarray(Image.fromarray(img).resize((args.crop_size, args.crop_size), Image.BICUBIC)) for img in images]
    pil_size=transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
    variants={
        "PIL (training transform)": np.stack([np.asarray(pil_size(Image.fromarray(b))) for b in big]),
        "OpenCV INTER_AREA": np.stack([cv2.resize(b, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA) for b in big]),
        "OpenCV INTER_LINEAR": np.stack([cv2.resize(b, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR) for b in big])

    }

    r, ref=[], None
    for name, arr in variants.items():
        pred= deployed_probs(deployment, predict_probs_per_model(models, preprocess_gray(arr, mean, std), device)).argmax(1)
        if ref is None:
            ref= pred
        mm=compute_metrics(y, pred)
        r.append({"resize": name, "macro_f1": round(mm["macro_f1"],4), "accuracy": round(mm["accuracy"],4),
                        "agreement_with_PIL": round(float((pred==ref).mean()), 4) })

    table= pd.DataFrame(r)
    print(table.to_string(index=False))
    ensure_dir(TABLES_DIR)
    table.to_csv(TABLES_DIR/"frozen_model_resize_parity.csv", index=False)
    best=table.iloc[1:].sort_values("agreement_with_PIL", ascending=False).iloc[0]["resize"]
    print(f"\n Use {best} in the webcam app (closd to training preprocessing)")


    if not(ok_f1 and ok_acc):
        sys.exit("\n[STOP] the frozen model doesn't reproduce its validation result")
    print("\nAll Ckecks passed: frozen model is ready for one time test evaluation")

if __name__=="__main__":
    main()

