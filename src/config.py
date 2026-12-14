

from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Project paths (all relative to the repository root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "fer2013"   # contains train/ and test/
SPLITS_DIR = PROJECT_ROOT / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
CONFIGS_DIR = PROJECT_ROOT / "configs"
RUNS_DIR = PROJECT_ROOT / "runs"
MODELS_DIR = PROJECT_ROOT / "models"

# Files produced by scripts/make_splits.py
TRAIN_SPLIT_CSV = SPLITS_DIR / "train_split.csv"
VAL_SPLIT_CSV = SPLITS_DIR / "val_split.csv"
TEST_INDEX_CSV = SPLITS_DIR / "test_index.csv"
EXCLUDED_CSV = SPLITS_DIR / "excluded_train_duplicates.csv"
NORM_STATS_JSON = SPLITS_DIR / "norm_stats.json"
SPLIT_INFO_JSON = SPLITS_DIR / "split_info.json"

# ---------------------------------------------------------------------------
# Dataset constants
# ---------------------------------------------------------------------------
# Alphabetical order = folder names = label indices 0..6 (same order as torchvision ImageFolder).
CLASS_NAMES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

IMAGE_SIZE = 48                                       # FER2013 images are 48 x 48 pixels
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

# ---------------------------------------------------------------------------
# Reproducibility and data partitioning
# ---------------------------------------------------------------------------
SEED = 42

# StratifiedGroupKFold with 7 folds; the first fold is the validation set (1/7 = ~14.3%).
VAL_N_SPLITS = 7

# Remove training images that are pixel-identical to a test image, to prevent leakage.
# The test set itself is never modified. Set to False to use the training folder unchanged.
EXCLUDE_TRAIN_DUPLICATES_OF_TEST = True


def resolve_path(path) -> Path:
    """Return an absolute path; relative paths are interpreted from the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path) -> dict:
    """Load a YAML experiment configuration file (used from Phase 3 onwards)."""
    with open(resolve_path(config_path), "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

EXPERIMENT_SEEDS = [42, 43, 44]