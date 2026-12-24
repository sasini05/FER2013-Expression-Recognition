from pathlib import Path
import yaml

PROJECT_ROOT= Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIR= PROJECT_ROOT / "data" / "fer2013"
SPLITS_DIR= PROJECT_ROOT / "splits"
RESULTS_DIR= PROJECT_ROOT / "results"
FIGURES_DIR= RESULTS_DIR / "figures"
TABLES_DIR= RESULTS_DIR / "tables"
CONFIGS_DIR= PROJECT_ROOT / "configs"
RUNS_DIR= PROJECT_ROOT / "runs"
MODELS_DIR= PROJECT_ROOT / "models"

TRAIN_SPLIT_CSV= SPLITS_DIR / "train_split.csv"
VAL_SPLIT_CSV= SPLITS_DIR / "val_split.csv"
TEST_INDEX_CSV= SPLITS_DIR / "test_index.csv"
NORM_STATS_JSON= SPLITS_DIR / "norm_stats.json"
SPLIT_INFO_JSON= SPLITS_DIR / "split_info.json"

#datset settings
CLASS_NAMES= ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES= len(CLASS_NAMES)
CLASS_TO_IDX= {name: idx for idx, name in enumerate(CLASS_NAMES)}
IMAGE_SIZE= 48
IMAGE_EXTENSIONS= {".png", ".jpg", ".jpeg", ".bmp"}

#Data partitioning
SEED= 42
VAL_N_SPLITS= 7

def resolve_path(path) -> Path:
    """Convert a path to an absolute path, using the project root for relative paths."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path) -> dict:
    """Read and return an experiment configuration from a YAML file."""
    with open(resolve_path(config_path), "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


EXPERIMENT_SEEDS = [42, 43, 44]
