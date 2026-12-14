

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from src.config import SEED


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch so experiments are repeatable.

    deterministic=True makes cuDNN choose deterministic algorithms
    (slightly slower on GPU, but results are reproducible).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the GPU if available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path) -> Path:
    """Create a folder (and its parents) if it does not exist, and return it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _to_builtin(obj):
    """Convert NumPy / Path objects into types the json module can write."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(data: dict, path) -> None:
    """Save a dictionary as nicely formatted JSON (LF line endings on every OS)."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, indent=2, default=_to_builtin)
        file.write("\n")


def load_json(path) -> dict:
    """Load a JSON file into a dictionary."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)