"""
test_pipeline.py
----------------
Fast sanity tests for the data pipeline, model and metrics.

Run from the project root:
    python -m pytest -q

Tests that need the image files are skipped automatically if data/fer2013 is missing.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import (CLASS_NAMES, DEFAULT_DATA_DIR, IMAGE_SIZE, NUM_CLASSES, TEST_INDEX_CSV,
                        TRAIN_SPLIT_CSV, VAL_SPLIT_CSV, load_config)
from src.dataset import (FERDataset, compute_class_weights, get_eval_transform,
                         get_train_transform, load_norm_stats, load_split_df, split_fingerprint)
from src.metrics import compute_metrics, per_class_metrics, top_confusions
from src.models import build_model, count_parameters

needs_data = pytest.mark.skipif(not (DEFAULT_DATA_DIR / "train").is_dir(),
                                reason="dataset not available at data/fer2013")


# ---------------------------------------------------------------------------
# Splits (Phase 2 outputs)
# ---------------------------------------------------------------------------
def test_splits_do_not_overlap():
    train = pd.read_csv(TRAIN_SPLIT_CSV)
    val = pd.read_csv(VAL_SPLIT_CSV)
    test = pd.read_csv(TEST_INDEX_CSV)
    assert set(train["path"]).isdisjoint(val["path"])
    assert set(train["pixel_hash"]).isdisjoint(val["pixel_hash"])
    assert train["path"].str.startswith("train/").all()
    assert val["path"].str.startswith("train/").all()      # validation is carved from the train folder
    assert test["path"].str.startswith("test/").all()


def test_all_classes_in_every_split():
    for csv_path in (TRAIN_SPLIT_CSV, VAL_SPLIT_CSV, TEST_INDEX_CSV):
        assert set(pd.read_csv(csv_path)["label"]) == set(CLASS_NAMES)

def test_split_fingerprint_is_stable():
    first, second = split_fingerprint(), split_fingerprint()
    assert first == second
    assert len(first) == 12 and all(c in "0123456789abcdef" for c in first)


def test_norm_stats_are_plausible():
    mean, std = load_norm_stats()
    assert 0.0 < mean < 1.0
    assert 0.0 < std < 0.5


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def test_eval_transform_output_shape_and_scale():
    mean, std = load_norm_stats()
    transform = get_eval_transform(mean, std)
    image = Image.fromarray(np.full((IMAGE_SIZE, IMAGE_SIZE), 128, dtype=np.uint8))
    tensor = transform(image)
    assert tensor.shape == (1, IMAGE_SIZE, IMAGE_SIZE)
    expected = (128 / 255 - mean) / std
    assert torch.allclose(tensor, torch.full_like(tensor, expected), atol=1e-4)


def test_eval_transform_handles_webcam_sized_colour_crop():
    """A colour face crop of any size must become a 1x48x48 tensor (needed in Phase 7)."""
    transform = get_eval_transform(*load_norm_stats())
    colour_crop = Image.fromarray(np.random.randint(0, 255, (130, 110, 3), dtype=np.uint8))
    assert transform(colour_crop).shape == (1, IMAGE_SIZE, IMAGE_SIZE)


def test_augmentation_keeps_shape():
    transform = get_train_transform(*load_norm_stats(), augmentation="standard")
    image = Image.fromarray(np.random.randint(0, 255, (IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8))
    assert transform(image).shape == (1, IMAGE_SIZE, IMAGE_SIZE)


def test_unknown_augmentation_is_rejected():
    with pytest.raises(ValueError):
        get_train_transform(0.5, 0.25, augmentation="does_not_exist")


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------
def test_class_weights_favour_rare_classes():
    labels = np.array([0] * 100 + [1] * 10 + list(range(2, NUM_CLASSES)) * 50)
    weights = compute_class_weights(labels)
    assert weights.shape == (NUM_CLASSES,)
    assert weights[1] > weights[0]                          # rarer class -> larger weight


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def test_baseline_model_from_config():
    model = build_model(load_config("configs/baseline.yaml")["model"])
    output = model(torch.randn(4, 1, IMAGE_SIZE, IMAGE_SIZE))
    assert output.shape == (4, NUM_CLASSES)
    assert count_parameters(model) > 0


@pytest.mark.parametrize("options", [
    {"batch_norm": True, "conv_dropout": 0.25, "fc_dropout": 0.5},
    {"channels": [32, 64, 128, 256], "convs_per_block": 2},
    {"channels": [64, 128, 256], "fc_units": 512},
])
def test_model_variants_output_shape(options):
    model = build_model({"name": "fer_cnn", **options})
    model.eval()
    assert model(torch.randn(2, 1, IMAGE_SIZE, IMAGE_SIZE)).shape == (2, NUM_CLASSES)


def test_unknown_model_option_is_rejected():
    with pytest.raises(ValueError):
        build_model({"name": "fer_cnn", "dropuot": 0.5})    # typo must not be silently ignored


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_perfect_predictions_give_perfect_metrics():
    y = np.arange(NUM_CLASSES).repeat(5)
    metrics = compute_metrics(y, y)
    assert metrics["accuracy"] == 1.0 and metrics["macro_f1"] == 1.0
    assert top_confusions(y, y).empty


def test_per_class_metrics_table():
    y_true = np.arange(NUM_CLASSES).repeat(3)
    y_pred = y_true.copy()
    y_pred[0] = 1                                           # one 'angry' predicted as 'disgust'
    table = per_class_metrics(y_true, y_pred)
    assert list(table.index) == CLASS_NAMES
    assert table.loc["angry", "recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert top_confusions(y_true, y_pred).iloc[0]["predicted"] == "disgust"


# ---------------------------------------------------------------------------
# Dataset on real files (skipped if the dataset is missing)
# ---------------------------------------------------------------------------
@needs_data
def test_dataset_returns_normalised_tensors():
    df = load_split_df("val", max_per_class=2)
    dataset = FERDataset(df, DEFAULT_DATA_DIR, get_eval_transform(*load_norm_stats()))
    image, label = dataset[0]
    assert image.shape == (1, IMAGE_SIZE, IMAGE_SIZE)
    assert image.dtype == torch.float32
    assert 0 <= label < NUM_CLASSES
    assert len(dataset) == 2 * NUM_CLASSES