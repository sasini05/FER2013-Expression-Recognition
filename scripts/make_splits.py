"""
make_splits.py
--------------
Phase 2 (approach B): dataset integrity checks, duplicate analysis WITHIN the
training folder, a reproducible stratified (duplicate-aware) train/validation
split of the provided TRAIN folder, and normalisation statistics.

Test-set policy (approach B):
    The provided train and test folders are used exactly as given. The TEST folder
    is only LISTED (file names and class folders) so the final evaluation knows
    which files to read. No test image is opened, hashed or analysed here; the test
    set is first read in the final evaluation, after the model has been selected.

Usage (from the project root, with .venv active):
    python scripts/make_splits.py
    python scripts/make_splits.py --data-dir data/fer2013

Outputs:
    splits/train_split.csv, splits/val_split.csv, splits/test_index.csv
    splits/norm_stats.json, splits/split_info.json
    results/tables/class_distribution.csv
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import sklearn
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

# Make "import src..." work when this file is run as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CLASS_NAMES, CLASS_TO_IDX, DEFAULT_DATA_DIR, IMAGE_EXTENSIONS, IMAGE_SIZE, NORM_STATS_JSON,
    SEED, SPLIT_INFO_JSON, TABLES_DIR, TEST_INDEX_CSV, TRAIN_SPLIT_CSV, VAL_N_SPLITS,
    VAL_SPLIT_CSV, resolve_path,
)
from src.utils import ensure_dir, save_json  # noqa: E402

# Columns written to the split CSV files
TRAIN_VAL_COLUMNS = ["path", "label", "label_idx", "pixel_hash"]
TEST_COLUMNS = ["path", "label", "label_idx"]          # no pixel information: test images are not opened

# Images whose pixel standard deviation is below this (on a 0-1 scale) are nearly blank
NEAR_BLANK_STD = 0.02


# ---------------------------------------------------------------------------
# 1. Training folder: read every image
# ---------------------------------------------------------------------------
def read_image_info(file_path: Path, data_dir: Path, class_name: str) -> dict:
    """Open one TRAINING image and return its metadata, a pixel hash and pixel sums."""
    info = {
        "path": file_path.relative_to(data_dir).as_posix(),   # e.g. "train/angry/img.jpg"
        "label": class_name,
        "label_idx": CLASS_TO_IDX[class_name],
        "readable": False,
        "width": None,
        "height": None,
        "mode": None,
        "pixel_hash": None,
        "pixel_sum": 0.0,
        "pixel_sqsum": 0.0,
        "n_pixels": 0,
        "pixel_std": None,
    }
    try:
        with Image.open(file_path) as img:
            info["width"], info["height"] = img.size
            info["mode"] = img.mode
            pixels = np.asarray(img.convert("L"), dtype=np.uint8)   # grayscale, as the model sees it
    except Exception as error:  # corrupted / unreadable file
        print(f"  [WARN] Could not read {file_path}: {error}")
        return info

    scaled = pixels.astype(np.float64) / 255.0
    # The hash identifies images with identical pixels (even if the file names differ)
    pixel_hash = hashlib.md5(pixels.tobytes() + str(pixels.shape).encode()).hexdigest()
    info.update(
        readable=True,
        pixel_hash=pixel_hash,
        pixel_sum=float(scaled.sum()),
        pixel_sqsum=float((scaled ** 2).sum()),
        n_pixels=int(scaled.size),
        pixel_std=float(scaled.std()),
    )
    return info


def list_image_files(class_dir: Path, label: str) -> list:
    """Sorted image files in one class folder (sorted, so results are deterministic)."""
    if not class_dir.is_dir():
        raise FileNotFoundError(f"Missing class folder: {class_dir}")
    all_files = sorted(p for p in class_dir.iterdir() if p.is_file())
    image_files = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]
    skipped = len(all_files) - len(image_files)
    if skipped:
        print(f"  [WARN] {label}: skipped {skipped} non-image file(s)")
    return image_files


def scan_train_folder(data_dir: Path) -> pd.DataFrame:
    """Read every image in data_dir/train/<class>/ into a DataFrame."""
    rows = []
    for class_name in CLASS_NAMES:
        files = list_image_files(data_dir / "train" / class_name, f"train/{class_name}")
        for file_path in tqdm(files, desc=f"  train/{class_name}", leave=False):
            rows.append(read_image_info(file_path, data_dir, class_name))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Test folder: list file names only (no image is opened)
# ---------------------------------------------------------------------------
def index_test_folder(data_dir: Path) -> pd.DataFrame:
    """List the test files and their class folders WITHOUT opening any image."""
    rows = []
    for class_name in CLASS_NAMES:
        for file_path in list_image_files(data_dir / "test" / class_name, f"test/{class_name}"):
            rows.append({
                "path": file_path.relative_to(data_dir).as_posix(),
                "label": class_name,
                "label_idx": CLASS_TO_IDX[class_name],
            })
    return pd.DataFrame(rows, columns=TEST_COLUMNS)


# ---------------------------------------------------------------------------
# 3. Integrity and duplicate analysis (training folder only)
# ---------------------------------------------------------------------------
def integrity_report(df: pd.DataFrame) -> dict:
    """Count unreadable, wrongly sized, non-grayscale and nearly blank training images."""
    readable = df["readable"]
    wrong_size = readable & ((df["width"] != IMAGE_SIZE) | (df["height"] != IMAGE_SIZE))
    report = {
        "total_images": int(len(df)),
        "unreadable": int((~readable).sum()),
        "not_48x48": int(wrong_size.sum()),
        "image_modes": {str(k): int(v) for k, v in df.loc[readable, "mode"].value_counts().items()},
        "near_blank": int((readable & (df["pixel_std"] < NEAR_BLANK_STD)).sum()),
    }
    print("\n[train] integrity")
    for key, value in report.items():
        print(f"  {key:<14}: {value}")
    return report


def duplicate_report(train_ok: pd.DataFrame) -> dict:
    """Pixel-identical images WITHIN the training folder (the test set is not examined)."""
    dup_mask = train_ok.duplicated("pixel_hash", keep=False)
    labels_per_group = train_ok[dup_mask].groupby("pixel_hash")["label"].nunique()
    report = {
        "train_images_in_duplicate_groups": int(dup_mask.sum()),
        "train_duplicate_groups": int(len(labels_per_group)),
        "train_duplicate_groups_with_conflicting_labels": int((labels_per_group > 1).sum()),
    }
    print("\nDuplicate analysis within the training folder (pixel-identical images)")
    for key, value in report.items():
        print(f"  {key:<48}: {value}")
    return report


# ---------------------------------------------------------------------------
# 4. Splitting and statistics
# ---------------------------------------------------------------------------
def stratified_group_split(pool: pd.DataFrame):
    """Stratified train/validation split where identical images share one side.

    StratifiedGroupKFold keeps class proportions similar in both parts, and keeps
    every group (images with the same pixel hash) entirely in train or in validation.
    The first of VAL_N_SPLITS folds is used as the validation set.
    """
    splitter = StratifiedGroupKFold(n_splits=VAL_N_SPLITS, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(
        splitter.split(X=pool, y=pool["label_idx"], groups=pool["pixel_hash"])
    )
    train_split = pool.iloc[train_idx].sort_values("path").reset_index(drop=True)
    val_split = pool.iloc[val_idx].sort_values("path").reset_index(drop=True)
    return train_split, val_split


def compute_norm_stats(train_split: pd.DataFrame) -> dict:
    """Mean and standard deviation of all training-split pixels on a [0, 1] scale."""
    n_pixels = train_split["n_pixels"].sum()
    mean = train_split["pixel_sum"].sum() / n_pixels
    variance = train_split["pixel_sqsum"].sum() / n_pixels - mean ** 2
    stats = {
        "mean": round(float(mean), 6),
        "std": round(float(np.sqrt(variance)), 6),
        "computed_on": "train_split only",
        "num_images": int(len(train_split)),
        "pixel_scale": "[0, 1] (pixel value / 255)",
    }
    print(f"\nNormalisation statistics (training split only): mean={stats['mean']}, std={stats['std']}")
    return stats


def class_distribution_table(train_all, train_split, val_split, test_index) -> pd.DataFrame:
    """Per-class counts and percentages for every partition."""
    def counts(df):
        return df["label"].value_counts().reindex(CLASS_NAMES, fill_value=0)

    table = pd.DataFrame({
        "train_folder": counts(train_all),
        "train_split": counts(train_split),
        "val_split": counts(val_split),
        "test_folder": counts(test_index),
    })
    for column in ["train_folder", "train_split", "val_split", "test_folder"]:
        table[f"{column}_pct"] = (100 * table[column] / table[column].sum()).round(2)
    table.index.name = "class"
    return table


# ---------------------------------------------------------------------------
# 5. Verification
# ---------------------------------------------------------------------------
def verify_splits(train_all, train_split, val_split, test_index) -> dict:
    """Automatic checks that the partitions are valid and leakage-free."""
    proportion_gap = (
        train_split["label"].value_counts(normalize=True)
        - val_split["label"].value_counts(normalize=True)
    ).abs().max() * 100

    checks = {
        "no_file_overlap_train_val": set(train_split["path"]).isdisjoint(val_split["path"]),
        "no_identical_images_across_train_val": set(train_split["pixel_hash"]).isdisjoint(
            val_split["pixel_hash"]
        ),
        "all_train_folder_images_accounted_for": (
            len(train_split) + len(val_split) + int((~train_all["readable"]).sum()) == len(train_all)
        ),
        "all_classes_present_in_val": set(val_split["label"]) == set(CLASS_NAMES),
        "test_index_has_all_classes": set(test_index["label"]) == set(CLASS_NAMES),
        "max_class_proportion_gap_pct": round(float(proportion_gap), 3),
    }
    print("\nVerification")
    for key, value in checks.items():
        print(f"  {key:<40}: {value}")

    hard_checks = [v for k, v in checks.items() if k != "max_class_proportion_gap_pct"]
    if not all(hard_checks):
        sys.exit("\n[FAIL] At least one split check failed - splits were NOT saved.")
    if proportion_gap > 1.0:
        print("  [WARN] Class proportions differ by more than 1 percentage point.")
    return checks


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def save_csv(df: pd.DataFrame, path: Path, columns=None) -> None:
    """Save a DataFrame to CSV with LF line endings (identical on Windows and Linux)."""
    ensure_dir(path.parent)
    df.to_csv(path, columns=columns, index=columns is None and df.index.name is not None,
              lineterminator="\n")
    print(f"  saved {path.relative_to(PROJECT_ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create reproducible FER2013 data splits.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help="Folder containing train/ and test/ (default: data/fer2013)")
    args = parser.parse_args()
    data_dir = resolve_path(args.data_dir)
    print(f"Dataset folder: {data_dir}")

    # 1. Read the training folder; only LIST the test folder
    print("\nScanning training images (this takes about a minute)...")
    train_all = scan_train_folder(data_dir)
    test_index = index_test_folder(data_dir)
    print(f"Test folder listed: {len(test_index)} files (no test image opened)")

    # 2. Integrity and duplicates (training folder only)
    integrity = integrity_report(train_all)
    pool = train_all[train_all["readable"]].reset_index(drop=True)
    duplicates = duplicate_report(pool)

    # 3. Split, statistics, verification
    train_split, val_split = stratified_group_split(pool)
    print(f"\nTraining pool: {len(pool)} images")
    print(f"Train split: {len(train_split)} | Validation split: {len(val_split)} "
          f"({100 * len(val_split) / len(pool):.2f}% of pool)")
    norm_stats = compute_norm_stats(train_split)
    checks = verify_splits(train_all, train_split, val_split, test_index)
    distribution = class_distribution_table(train_all, train_split, val_split, test_index)

    # 4. Save outputs
    print("\nSaving outputs")
    save_csv(train_split, TRAIN_SPLIT_CSV, TRAIN_VAL_COLUMNS)
    save_csv(val_split, VAL_SPLIT_CSV, TRAIN_VAL_COLUMNS)
    save_csv(test_index, TEST_INDEX_CSV, TEST_COLUMNS)
    save_csv(distribution, TABLES_DIR / "class_distribution.csv")
    save_json(norm_stats, NORM_STATS_JSON)
    save_json({
        "data_dir_name": data_dir.name,
        "class_names": CLASS_NAMES,
        "seed": SEED,
        "split_method": (f"StratifiedGroupKFold(n_splits={VAL_N_SPLITS}, shuffle=True, "
                         f"random_state={SEED}); first fold = validation; groups = pixel hash"),
        "test_set_policy": ("approach B: train and test folders used exactly as provided; test files "
                            "listed by name only, no test image opened before the final evaluation"),
        "counts": {
            "train_folder": len(train_all),
            "test_folder": len(test_index),
            "train_split": len(train_split),
            "val_split": len(val_split),
        },
        "val_fraction_of_pool": round(len(val_split) / len(pool), 4),
        "integrity_train": integrity,
        "duplicates_within_train": duplicates,
        "checks": checks,
        "library_versions": {
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "pillow": PIL.__version__,
        },
    }, SPLIT_INFO_JSON)
    print("  saved splits/norm_stats.json and splits/split_info.json")

    print("\nClass distribution:")
    print(distribution[["train_folder", "train_split", "val_split", "test_folder",
                        "train_folder_pct", "test_folder_pct"]].to_string())
    print("\nDone.")


if __name__ == "__main__":
    main()