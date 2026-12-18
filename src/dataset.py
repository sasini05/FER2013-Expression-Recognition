"""
dataset.py
----------
Dataset class, preprocessing transforms and DataLoaders.

Preprocessing is defined once here. The same evaluation transform is used for
validation, the locked test evaluation (Phase 6) and the webcam app (Phase 7),
so every image reaches the model in exactly the same form.
"""

import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (IMAGE_SIZE, NORM_STATS_JSON, NUM_CLASSES, SEED, TEST_INDEX_CSV,
                        TRAIN_SPLIT_CSV, VAL_SPLIT_CSV, resolve_path)
from src.utils import load_json

SPLIT_FILES = {"train": TRAIN_SPLIT_CSV, "val": VAL_SPLIT_CSV, "test": TEST_INDEX_CSV}
AUGMENTATION_OPTIONS = ("none", "standard", "robust")
CLASS_WEIGHT_OPTIONS = ("balanced", "sqrt")


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def split_fingerprint() -> str:
    """Short SHA-256 fingerprint of the split files and normalisation statistics.

    Every training run records it, so runs made on different data splits can never be
    compared by mistake. Line endings are normalised, so Windows and Colab agree.
    """
    digest = hashlib.sha256()
    for path in (TRAIN_SPLIT_CSV, VAL_SPLIT_CSV, NORM_STATS_JSON):
        text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()[:12]


def load_norm_stats():
    """Return (mean, std) computed on the training split in Phase 2."""
    stats = load_json(NORM_STATS_JSON)
    return stats["mean"], stats["std"]


def get_eval_transform(mean: float, std: float):
    """Preprocessing for validation, test and webcam images (no randomness).

    Grayscale -> resize to 48x48 -> tensor in [0, 1] -> normalise with training statistics.
    FER2013 images are already 48x48 grayscale, so the first two steps change nothing for
    them, but they are essential for webcam face crops of any size and colour.
    """
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[mean], std=[std]),
    ])


def get_train_transform(mean: float, std: float, augmentation: str = "none"):
    """Preprocessing for training images, optionally with data augmentation.

    none     - same as evaluation (no randomness)
    standard - flip + small rotation/shift/zoom (experiment E3; used by every Stage 5C run)
    robust   - standard + brightness/contrast jitter + random erasing (Stage 5C variant C3):
               imitates webcam lighting changes and partial occlusion (hands, glasses)
    """
    if augmentation == "none":
        return get_eval_transform(mean, std)
    if augmentation not in AUGMENTATION_OPTIONS:
        raise ValueError(f"Unknown augmentation '{augmentation}'. Options: {AUGMENTATION_OPTIONS}")

    steps = [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),          # expressions are left-right symmetric
        transforms.RandomAffine(degrees=10,               # small head tilt
                                translate=(0.1, 0.1),     # small shift (imperfect face crops)
                                scale=(0.9, 1.1)),        # small zoom
    ]
    if augmentation == "robust":
        steps.append(transforms.ColorJitter(brightness=0.3, contrast=0.3))   # lighting changes
    steps += [transforms.ToTensor(), transforms.Normalize(mean=[mean], std=[std])]
    if augmentation == "robust":
        # Blank out a small random rectangle (value 0 = the training mean after normalisation)
        steps.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0))
    return transforms.Compose(steps)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def load_split_df(split: str, max_per_class: int = None) -> pd.DataFrame:
    """Read a split CSV. max_per_class takes a small, reproducible subset (smoke tests only)."""
    df = pd.read_csv(SPLIT_FILES[split])
    if max_per_class is not None:
        df = (df.sample(frac=1.0, random_state=SEED)
                .groupby("label_idx").head(max_per_class)
                .sort_values("path")
                .reset_index(drop=True))
    return df


class FERDataset(Dataset):
    """FER2013 images listed in a split DataFrame.

    All images are loaded into memory once (about 2.3 KB each), which avoids slow
    disk reads in every epoch.
    """

    def __init__(self, split_df: pd.DataFrame, data_dir, transform):
        data_dir = Path(data_dir)
        self.paths = split_df["path"].tolist()
        self.labels = split_df["label_idx"].to_numpy(dtype=np.int64)
        self.transform = transform
        self.images = np.stack([
            np.asarray(Image.open(data_dir / rel_path).convert("L"), dtype=np.uint8)
            for rel_path in self.paths
        ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])            # 48x48 uint8 -> grayscale PIL image
        return self.transform(image), int(self.labels[index])


def compute_class_weights(labels, mode: str = "balanced") -> torch.Tensor:
    """Class weights for the training loss, computed from training labels only.

    balanced - n_samples / (n_classes * n_samples_in_class)   (experiment E4)
    sqrt     - square root of the balanced weights, rescaled so the average weight per
               training image is 1 (Stage 5C variant C2). Softer than 'balanced': rare
               classes still count more, but frequent classes are penalised less, which
               E4 showed was the cost of full balancing.
    """
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    weights = len(labels) / (NUM_CLASSES * counts)
    if mode == "sqrt":
        weights = np.sqrt(weights)
        weights = weights * len(labels) / np.sum(weights * counts)   # mean weight per image = 1
    elif mode != "balanced":
        raise ValueError(f"Unknown class-weight mode '{mode}'. Options: {CLASS_WEIGHT_OPTIONS}")
    return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------
def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own reproducible random seed (for augmentation)."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_loader(dataset, data_cfg: dict, shuffle: bool, seed: int) -> DataLoader:
    num_workers = data_cfg["num_workers"]
    return DataLoader(
        dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )


def create_train_val_loaders(data_cfg: dict, seed: int = SEED, max_per_class: int = None):
    """Training and validation loaders. The test set is deliberately NOT available here."""
    mean, std = load_norm_stats()
    data_dir = resolve_path(data_cfg["data_dir"])

    train_df = load_split_df("train", max_per_class)
    val_df = load_split_df("val", max_per_class)
    print(f"Loading images into memory: train {len(train_df)}, validation {len(val_df)} ...")

    train_set = FERDataset(train_df, data_dir,
                           get_train_transform(mean, std, data_cfg["augmentation"]))
    val_set = FERDataset(val_df, data_dir, get_eval_transform(mean, std))

    train_loader = _make_loader(train_set, data_cfg, shuffle=True, seed=seed)
    val_loader = _make_loader(val_set, data_cfg, shuffle=False, seed=seed)
    return train_loader, val_loader


def create_val_loader(data_cfg: dict) -> DataLoader:
    """Validation loader only (no training images loaded) - used by post-processing scripts."""
    mean, std = load_norm_stats()
    val_set = FERDataset(load_split_df("val"), resolve_path(data_cfg["data_dir"]),
                         get_eval_transform(mean, std))
    return _make_loader(val_set, data_cfg, shuffle=False, seed=SEED)


def create_test_loader(data_cfg: dict) -> DataLoader:
    """Test loader - used ONLY by scripts/evaluate_test.py in Phase 6, after model selection."""
    mean, std = load_norm_stats()
    test_set = FERDataset(load_split_df("test"), resolve_path(data_cfg["data_dir"]),
                          get_eval_transform(mean, std))
    return _make_loader(test_set, data_cfg, shuffle=False, seed=SEED)
