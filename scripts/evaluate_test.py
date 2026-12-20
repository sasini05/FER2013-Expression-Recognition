"""
evaluate_test.py
----------------
Phase 6: the ONE-TIME evaluation on the test set, after the final model is frozen.

This is the first and only script that opens the test images. Everything it does was fixed in
the evidence log before it was run (pre-registered plan):

  1. Integrity of the test images (readable, 48x48, class counts).
  2. Test metrics for the baseline (3 seeds, mean +/- std) and the final model (each seed and
     the deployed ensemble): accuracy, macro/weighted precision-recall-F1, per-class metrics,
     confusion matrices, top confusions.
  3. 95% bootstrap confidence intervals (2,000 resamples) for accuracy and macro-F1 of the
     baseline's representative seed and the final model, plus their paired difference;
     exact McNemar test between the two.
  4. Calibration on test: expected calibration error before/after the frozen temperature.
  5. Train-test duplicate check: exact (pixel hash) and near-duplicate (dHash, Hamming
     distance <= 3), and the scores with those test images removed.
  6. Robustness: dark, bright, low-contrast, blurred and partly covered test faces,
     C0 ensemble vs C3 ensemble (the single difference between them is robust augmentation).

Nothing here changes the model; results must not be used to tune anything.

Usage (from the project root, with the dataset in data/fer2013 and the baseline and C0 runs in runs/):
    python scripts/evaluate_test.py
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (CLASS_NAMES, DEFAULT_DATA_DIR, EXPERIMENT_SEEDS, FIGURES_DIR,  # noqa: E402
                        RESULTS_DIR, RUNS_DIR, TABLES_DIR, resolve_path)
from src.dataset import load_norm_stats, load_split_df, split_fingerprint  # noqa: E402
from src.deployment import (deployed_probs, load_deployment, load_ensemble,  # noqa: E402
                            predict_probs_per_model, preprocess_gray)
from src.evaluation import (PERTURBATIONS, bootstrap_ci, dhash64, load_gray_images,  # noqa: E402
                            mcnemar_exact, min_hamming, perturb, pixel_md5)
from src.inference import expected_calibration_error  # noqa: E402
from src.metrics import (compute_confusion_matrix, compute_metrics, per_class_metrics,  # noqa: E402
                         top_confusions)
from src.models import load_model_from_checkpoint  # noqa: E402
from src.plots import (plot_confidence_histogram, plot_confusion_matrix,  # noqa: E402
                       plot_misclassified_examples, save_figure)
from src.utils import ensure_dir, get_device, load_json, save_json  # noqa: E402

# ---- pre-registered settings (do not change after seeing results) ----------
N_BOOT = 2000
NEAR_DUP_THRESHOLD = 3            # dHash Hamming distance counted as a near-duplicate
SENSITIVITY_THRESHOLDS = [0, 3, 6]
BASELINE = "baseline"
ROBUSTNESS_REFERENCE = "c0_vggbn"


def run_dirs(runs_dir: Path, experiment: str):
    dirs = [runs_dir / f"{experiment}_seed{s}" for s in EXPERIMENT_SEEDS]
    missing = [d.name for d in dirs if not (d / "best.pt").exists()]
    return dirs, missing


def representative_seed(dirs) -> int:
    """Seed whose VALIDATION macro-F1 is closest to the median (chosen without the test set)."""
    scores = {int(d.name.split("seed")[-1]): load_json(d / "metrics.json")["val"]["macro_f1"] for d in dirs}
    median = float(np.median(list(scores.values())))
    return min(scores, key=lambda s: (abs(scores[s] - median), s))


def check_integrity(test_df: pd.DataFrame, data_dir: Path) -> dict:
    bad, sizes, modes = [], {}, {}
    for rel in test_df["path"]:
        try:
            with Image.open(data_dir / rel) as img:
                sizes[img.size] = sizes.get(img.size, 0) + 1
                modes[img.mode] = modes.get(img.mode, 0) + 1
                img.convert("L").load()
        except Exception as error:  # unreadable file
            bad.append(f"{rel}: {error}")
    return {"n_listed": int(len(test_df)), "n_unreadable": len(bad), "unreadable": bad[:20],
            "sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()}, "modes": modes,
            "class_counts": test_df["label"].value_counts().reindex(CLASS_NAMES).astype(int).to_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time test evaluation (Phase 6).")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-run only to recover from a crash or a bug; record why in the evidence log")
    args = parser.parse_args()
    data_dir, runs_dir = resolve_path(args.data_dir), resolve_path(args.runs_dir)
    ensure_dir(TABLES_DIR), ensure_dir(FIGURES_DIR)

    if (RESULTS_DIR / "test_evaluation.json").exists() and not args.overwrite:
        sys.exit("[STOP] The test set has already been evaluated (results/test_evaluation.json). "
                 "Phase 6 runs once; use --overwrite only after a crash or bug, and log the reason.")

    # ---- frozen model and guards ----------------------------------------------
    deployment = load_deployment()
    if split_fingerprint() != deployment["split_fingerprint"]:
        sys.exit("[STOP] Split fingerprint differs from the frozen model's.")
    device = get_device()
    final_models = load_ensemble(deployment, device)          # stops if any hash differs
    base_dirs, missing = run_dirs(runs_dir, BASELINE)
    if missing:
        sys.exit(f"[STOP] Baseline runs missing in {runs_dir}: {missing}")
    base_rep = representative_seed(base_dirs)
    print(f"Final model: {deployment['experiment']} ({deployment['inference_option']}) | "
          f"baseline representative seed {base_rep} | device {device}")

    # ---- 1. integrity -------------------------------------------------------------
    test_df = load_split_df("test")
    integrity = check_integrity(test_df, data_dir)
    print(f"\n1. Test images: {integrity['n_listed']} listed, {integrity['n_unreadable']} unreadable, "
          f"sizes {integrity['sizes']}, modes {integrity['modes']}")
    if integrity["n_unreadable"]:
        sys.exit("[STOP] Unreadable test images - see results/test_evaluation.json")
    images = load_gray_images(test_df["path"], data_dir)
    y = test_df["label_idx"].to_numpy()
    mean, std = load_norm_stats()
    x = preprocess_gray(images, mean, std)

    # ---- 2. metrics ----------------------------------------------------------------
    base_models = [load_model_from_checkpoint(d / "best.pt", device)[0] for d in base_dirs]
    base_probs = predict_probs_per_model(base_models, x, device)
    final_per_model = predict_probs_per_model(final_models, x, device)
    final_probs_raw = deployed_probs(deployment, final_per_model, calibrated=False)
    final_probs = deployed_probs(deployment, final_per_model, calibrated=True)
    final_pred = final_probs.argmax(1)
    base_pred_rep = base_probs[EXPERIMENT_SEEDS.index(base_rep)].argmax(1)

    rows = []
    for seed, probs in zip(EXPERIMENT_SEEDS, base_probs):
        rows.append({"model": "baseline", "variant": f"seed{seed}", **compute_metrics(y, probs.argmax(1))})
    for item, probs in zip(deployment["checkpoints"], final_per_model):
        rows.append({"model": "final", "variant": f"seed{item['seed']}", **compute_metrics(y, probs.argmax(1))})
    rows.append({"model": "final", "variant": deployment["inference_option"], **compute_metrics(y, final_pred)})
    seed_table = pd.DataFrame(rows)
    seed_table.round(4).to_csv(TABLES_DIR / "test_seed_metrics.csv", index=False)

    metric_cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    singles = seed_table[seed_table["variant"].str.startswith("seed")]
    summary = singles.groupby("model")[metric_cols].agg(["mean", "std"]).round(4)
    summary.to_csv(TABLES_DIR / "test_summary.csv")
    print("\n2. Test metrics (single models: mean over 3 seeds)")
    print(summary.to_string())
    ens = seed_table.iloc[-1]
    print(f"   Final model ({deployment['inference_option']}): accuracy {ens['accuracy']:.4f}, "
          f"macro-F1 {ens['macro_f1']:.4f}")

    per_class = pd.concat({"baseline_seed%d" % base_rep: per_class_metrics(y, base_pred_rep),
                           "final": per_class_metrics(y, final_pred)}, axis=1)
    per_class.to_csv(TABLES_DIR / "test_per_class.csv")
    top_confusions(y, final_pred, k=8).to_csv(TABLES_DIR / "test_top_confusions_final.csv", index=False)
    for name, pred in [("final", final_pred), (f"baseline_seed{base_rep}", base_pred_rep)]:
        fig = plot_confusion_matrix(compute_confusion_matrix(y, pred, normalize=True),
                                    title=f"Test confusion matrix - {name} (row-normalised)", normalized=True)
        save_figure(fig, FIGURES_DIR / f"test_confusion_{name}.png")
        plt.close(fig)
    test_pred = pd.DataFrame({"path": test_df["path"], "true_label": test_df["label"],
                              "pred_label": [CLASS_NAMES[i] for i in final_pred],
                              "confidence": final_probs.max(1).round(4),
                              "baseline_pred_label": [CLASS_NAMES[i] for i in base_pred_rep]})
    test_pred.to_csv(TABLES_DIR / "test_predictions_final.csv", index=False)
    # error examples and confidence of the final model (calibrated confidence, as the app shows it)
    worst = top_confusions(y, final_pred, k=6)
    try:
        fig = plot_misclassified_examples(test_pred, data_dir, list(zip(worst["true"], worst["predicted"])),
                                          n_per_pair=6, title="Final model - most confident test errors")
        save_figure(fig, FIGURES_DIR / "test_misclassified_final.png")
        plt.close(fig)
    except ValueError:
        print("   (no misclassified pairs to plot)")
    fig = plot_confidence_histogram(test_pred, title="Final model - test confidence, correct vs incorrect")
    save_figure(fig, FIGURES_DIR / "test_confidence_final.png")
    plt.close(fig)
    wrong = test_pred["true_label"] != test_pred["pred_label"]
    confident_errors = float((test_pred.loc[wrong, "confidence"] >= 0.8).mean()) if wrong.any() else 0.0

    # ---- 3. confidence intervals and McNemar -----------------------------------------
    names = {f"baseline_seed{base_rep}": base_pred_rep, "final": final_pred}
    ci = bootstrap_ci(y, names, n_boot=N_BOOT, seed=42)
    ci_table = pd.DataFrame([{"model": k[0], "metric": k[1], "value": v[0], "ci_low": v[1], "ci_high": v[2]}
                             for k, v in ci.items()]).round(4)
    ci_table.to_csv(TABLES_DIR / "test_bootstrap_ci.csv", index=False)
    mc = mcnemar_exact(y, base_pred_rep, final_pred)
    print("\n3. 95% bootstrap confidence intervals")
    print(ci_table.to_string(index=False))
    print(f"   McNemar: baseline right/final wrong {mc['a_right_b_wrong']}, baseline wrong/final right "
          f"{mc['a_wrong_b_right']}, p = {mc['p_value']:.3g}")

    # ---- 4. calibration ------------------------------------------------------------
    calib = {"ece_before_temperature": expected_calibration_error(final_probs_raw, y),
             "ece_after_temperature": expected_calibration_error(final_probs, y),
             "temperature": deployment.get("temperature")}
    print(f"\n4. Calibration: ECE {calib['ece_before_temperature']:.4f} -> {calib['ece_after_temperature']:.4f} "
          f"(temperature {calib['temperature']})")

    # ---- 5. train-test duplicates ------------------------------------------------------
    train_df = pd.concat([load_split_df("train"), load_split_df("val")], ignore_index=True)
    train_hashes = set(train_df["pixel_hash"])
    exact = np.array([pixel_md5(img) in train_hashes for img in images])
    print("\n5. Duplicate check: hashing the training folder ...")
    train_images = load_gray_images(train_df["path"], data_dir)
    dist, nearest = min_hamming(dhash64(images), dhash64(train_images))
    near = exact | (dist <= NEAR_DUP_THRESHOLD)
    dup_table = pd.DataFrame({"path": test_df["path"], "label": test_df["label"], "exact_duplicate": exact,
                              "min_dhash_distance": dist,
                              "nearest_train_path": train_df["path"].to_numpy()[nearest],
                              "nearest_train_label": train_df["label"].to_numpy()[nearest]})
    dup_table.to_csv(TABLES_DIR / "test_duplicates.csv", index=False)
    sens = {f"dhash<={t}": int(np.sum(exact | (dist <= t))) for t in SENSITIVITY_THRESHOLDS}
    subsets = []
    for subset, mask in [("all test images", np.ones(len(y), bool)),
                         ("without exact duplicates", ~exact),
                         (f"without exact + near duplicates (dHash<={NEAR_DUP_THRESHOLD})", ~near)]:
        for name, pred in names.items():
            m = compute_metrics(y[mask], pred[mask])
            subsets.append({"subset": subset, "n_images": int(mask.sum()), "model": name,
                            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
    subset_table = pd.DataFrame(subsets).round(4)
    subset_table.to_csv(TABLES_DIR / "test_duplicate_subsets.csv", index=False)
    # labels of exact duplicates, compared with EVERY identical training image (not the dHash neighbour)
    labels_by_hash = train_df.groupby("pixel_hash")["label"].agg(lambda s: set(s)).to_dict()
    test_hashes = [pixel_md5(img) for img in images]
    label_conflicts = int(sum(1 for is_dup, h, lab in zip(exact, test_hashes, test_df["label"])
                              if is_dup and labels_by_hash[h] != {lab}))
    print(f"   exact duplicates: {int(exact.sum())} | near (incl. exact) by threshold: {sens}")
    print(subset_table.to_string(index=False))

    pairs = dup_table[~exact].nsmallest(12, "min_dhash_distance")
    if len(pairs):
        fig, axes = plt.subplots(2, len(pairs), figsize=(1.3 * len(pairs), 3.2))
        axes = np.atleast_2d(axes)
        for j, (_, r) in enumerate(pairs.iterrows()):
            for i, (rel, lab) in enumerate([(r["path"], r["label"]),
                                            (r["nearest_train_path"], r["nearest_train_label"])]):
                ax = axes[i, j]
                ax.imshow(Image.open(data_dir / rel).convert("L"), cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{'test' if i == 0 else 'train'}: {lab}" + (f"\nd={r['min_dhash_distance']}" if i == 0 else ""),
                             fontsize=6)
                ax.axis("off")
        fig.suptitle("Closest non-identical test/train pairs (dHash distance)", fontsize=8)
        save_figure(fig, FIGURES_DIR / "test_near_duplicate_examples.png")
        plt.close(fig)

    # ---- 6. robustness --------------------------------------------------------------
    robustness = None
    if not args.skip_robustness:
        ref_dirs, missing = run_dirs(runs_dir, ROBUSTNESS_REFERENCE)
        if missing:
            print(f"\n6. Robustness skipped: {ROBUSTNESS_REFERENCE} runs missing {missing}")
        else:
            ref_models = [load_model_from_checkpoint(d / "best.pt", device)[0] for d in ref_dirs]
            rows = []
            print("\n6. Robustness (macro-F1 on perturbed test images)")
            for kind in PERTURBATIONS:
                xp = preprocess_gray(perturb(images, kind), mean, std)
                for name, models in [(f"{ROBUSTNESS_REFERENCE} ensemble", ref_models),
                                     (f"{deployment['experiment']} ensemble", final_models)]:
                    pred = predict_probs_per_model(models, xp, device).mean(0).argmax(1)
                    m = compute_metrics(y, pred)
                    rows.append({"perturbation": kind, "model": name,
                                 "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
                print(f"   {kind:13s} " + "  ".join(f"{r['model']}: {r['macro_f1']:.4f}" for r in rows[-2:]))
            robustness = pd.DataFrame(rows).round(4)
            robustness.to_csv(TABLES_DIR / "test_robustness.csv", index=False)
            pivot = robustness.pivot(index="perturbation", columns="model", values="macro_f1").reindex(PERTURBATIONS)
            fig, ax = plt.subplots(figsize=(7, 3.5))
            pivot.plot(kind="bar", ax=ax, color=["#bdbdbd", "#2b6cb0"], width=0.75)
            ax.set_ylabel("Test macro-F1")
            ax.set_xlabel("")
            ax.set_title("Robustness to webcam-like changes: C0 vs C3 (robust augmentation)", fontsize=9)
            ax.legend(fontsize=7, frameon=False)
            plt.xticks(rotation=0)
            save_figure(fig, FIGURES_DIR / "test_robustness.png")
            plt.close(fig)

    # ---- summary ---------------------------------------------------------------------
    save_json({
        "final_model": deployment["experiment"], "inference_option": deployment["inference_option"],
        "split_fingerprint": deployment["split_fingerprint"], "baseline_representative_seed": base_rep,
        "integrity": integrity,
        "final_model_test": {k: float(ens[k]) for k in metric_cols},
        "mcnemar_baseline_vs_final": mc, "calibration": calib,
        "final_errors_with_confidence_ge_0.8": round(confident_errors, 4),
        "duplicates": {"exact": int(exact.sum()), "near_threshold": NEAR_DUP_THRESHOLD,
                       "near_incl_exact": int(near.sum()), "by_threshold": sens,
                       "exact_with_different_label": label_conflicts},
        "settings": {"n_boot": N_BOOT, "perturbations": PERTURBATIONS,
                     "robustness_reference": ROBUSTNESS_REFERENCE},
    }, RESULTS_DIR / "test_evaluation.json")
    print("\nSaved results/test_evaluation.json, tables test_*.csv and figures test_*.png")


if __name__ == "__main__":
    main()
