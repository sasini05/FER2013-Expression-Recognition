"""Tests for the Stage 5C additions (new model, training options, inference helpers).

Run from the project root:  python -m pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import DEFAULT_CONFIG, build_optimizer, build_scheduler, merge_dicts  # noqa: E402
from src.config import load_config  # noqa: E402
from src.dataset import compute_class_weights, get_train_transform  # noqa: E402
from src.inference import (apply_temperature, expected_calibration_error,  # noqa: E402
                           fit_temperature)
from src.models import build_model, count_parameters  # noqa: E402

STAGE5C = ["c0_vggbn", "c1_vggbn_head_dropout", "c2_vggbn_sqrt_weights", "c3_vggbn_robust_aug"]


def full_config(name):
    return merge_dicts(DEFAULT_CONFIG, load_config(PROJECT_ROOT / "configs" / f"{name}.yaml"))


def test_fer_vgg_output_and_size():
    model = build_model({"name": "fer_vgg"})
    assert model(torch.zeros(4, 1, 48, 48)).shape == (4, 7)
    assert count_parameters(model) == 4_689_735


def test_fer_vgg_rejects_fer_cnn_options():
    with pytest.raises(ValueError):
        build_model({"name": "fer_vgg", "fc_units": 256})


def test_stage5c_variants_differ_from_c0_in_one_setting():
    c0 = full_config("c0_vggbn")
    for name in STAGE5C[1:]:
        cfg = full_config(name)
        changes = [(section, key) for section in ("data", "model", "training")
                   for key in c0[section] if c0[section][key] != cfg[section][key]]
        assert len(changes) == 1, (name, changes)


def test_sqrt_class_weights_are_softer_and_average_one():
    labels = np.array([0] * 400 + [1] * 40 + [2] * 400 + [3] * 700 + [4] * 500 + [5] * 480 + [6] * 300)
    balanced = compute_class_weights(labels, "balanced").numpy()
    soft = compute_class_weights(labels, "sqrt").numpy()
    counts = np.bincount(labels)
    assert np.isclose(np.sum(soft * counts) / len(labels), 1.0)        # mean weight per image = 1
    assert soft.argmax() == balanced.argmax() == 1                     # rarest class weighted most
    assert soft.max() / soft.min() < balanced.max() / balanced.min()   # softer than balanced


def test_robust_augmentation_output_shape():
    from PIL import Image
    image = Image.fromarray(np.random.randint(0, 255, (48, 48), dtype=np.uint8))
    out = get_train_transform(0.5, 0.25, "robust")(image)
    assert out.shape == (1, 48, 48)


def test_warmup_then_cosine_schedule():
    cfg = full_config("c0_vggbn")["training"]
    model = torch.nn.Linear(2, 2)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    lrs = []
    for _ in range(cfg["epochs"]):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert np.isclose(lrs[0], 0.1 * cfg["learning_rate"])              # warm-up starts at 10%
    assert np.isclose(lrs[cfg["warmup_epochs"]], cfg["learning_rate"])  # full LR after warm-up
    assert lrs[-1] < 0.01 * cfg["learning_rate"]                       # cosine decays to ~0


def test_temperature_scaling_recovers_known_temperature():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=(5000, 7))
    true_prob = torch.softmax(torch.tensor(logits / 2.0), dim=1).numpy()      # well calibrated
    y = np.array([rng.choice(7, p=p) for p in true_prob])
    overconfident = torch.softmax(torch.tensor(logits), dim=1).numpy()        # T = 2 needed
    t = fit_temperature(overconfident, y)
    assert 1.8 < t < 2.2
    assert (apply_temperature(overconfident, t).argmax(1) == overconfident.argmax(1)).all()
    assert expected_calibration_error(apply_temperature(overconfident, t), y) < \
        expected_calibration_error(overconfident, y)
