"""
Tests for Stage 5D (experiments connecting the baseline and the final C3 model).

Part A (E8-E11): one C3 component added to the baseline.
Part B (c3_*):   one component removed from C3.

Checks that every new config builds a working model, that each differs from its reference
in exactly the intended settings (a controlled, single-factor change), and that the
baseline and C3 models are unchanged (so earlier runs and the frozen checkpoints still load).

Run from the project root:  python -m pytest -q tests/test_stage5d.py
"""

import sys
from pathlib import Path

import pytest
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model, count_parameters  # noqa: E402

CONFIGS = PROJECT_ROOT / "configs"
IGNORED = {"experiment_name", "description"}

# config -> (reference config, settings expected to differ)
EXPECTED = {
    "e8_gap_head": ("baseline", {"model.head"}),
    "e9_adamw_weight_decay": ("baseline", {"training.optimizer", "training.weight_decay"}),
    "e10_label_smoothing": ("baseline", {"training.label_smoothing"}),
    "e11_robust_augmentation": ("baseline", {"data.augmentation"}),
    "e12_four_blocks": ("baseline", {"model.channels"}),
    "e13_60_epochs": ("baseline", {"training.epochs"}),
    "c3_three_blocks": ("c3_vggbn_robust_aug", {"model.channels"}),
    "c3_no_batchnorm": ("c3_vggbn_robust_aug", {"model.batch_norm"}),
    "c3_fc_head": ("c3_vggbn_robust_aug", {"model.head"}),
    "c3_one_conv_per_block": ("c3_vggbn_robust_aug", {"model.convs_per_block"}),
    "c3_no_label_smoothing": ("c3_vggbn_robust_aug", {"training.label_smoothing"}),
    "c3_adam_no_weight_decay": ("c3_vggbn_robust_aug", {"training.optimizer", "training.weight_decay"}),
    "c3_constant_lr": ("c3_vggbn_robust_aug", {"training.scheduler", "training.warmup_epochs"}),
    "c3_40_epochs": ("c3_vggbn_robust_aug", {"training.epochs"}),
}


def load(name: str) -> dict:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def flatten(cfg: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in cfg.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, path + "."))
        elif key not in IGNORED:
            # Text settings are case-insensitive in train.py (adamW = adamw)
            flat[path] = value.lower() if isinstance(value, str) else value
    return flat


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_config_changes_only_the_intended_settings(name):
    reference, expected = EXPECTED[name]
    new, ref = flatten(load(name)), flatten(load(reference))
    changed = {k for k in set(new) | set(ref) if new.get(k, ref.get(k)) != ref.get(k, new.get(k))
               or (k in new) != (k in ref)}
    # A key present only in the new config counts as a change unless it equals the training default
    defaults = {"training.label_smoothing": 0.0, "model.head": None}
    changed = {k for k in changed if not (k not in ref and new.get(k) == defaults.get(k))}
    assert changed == expected, f"{name}: changed {sorted(changed)}, expected {sorted(expected)}"
    assert load(name)["experiment_name"] == name


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_config_builds_a_working_model(name):
    model = build_model(load(name)["model"]).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 48, 48))
    assert out.shape == (2, 7)


def test_reference_models_are_unchanged():
    assert count_parameters(build_model(load("baseline")["model"])) == 1_274_375
    assert count_parameters(build_model(load("c3_vggbn_robust_aug")["model"])) == 4_689_735


def test_gap_head_removes_the_large_fc_layer():
    baseline = count_parameters(build_model(load("baseline")["model"]))
    gap = count_parameters(build_model(load("e8_gap_head")["model"]))
    assert gap < baseline / 5          # most baseline parameters sit in the FC-256 layer
