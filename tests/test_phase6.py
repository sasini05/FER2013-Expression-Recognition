"""Tests for the freeze / Phase 6 helpers. Run from the project root: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import get_eval_transform  # noqa: E402
from src.deployment import deployed_probs, preprocess_gray, sha256_of_file, verify_checkpoints  # noqa: E402
from src.evaluation import (bootstrap_ci, dhash64, mcnemar_exact, min_hamming, perturb,  # noqa: E402
                            PERTURBATIONS)

RNG = np.random.default_rng(0)


def faces(n=20):
    """Smooth random 48x48 'faces' (low-frequency patterns, like real images)."""
    small = RNG.integers(0, 256, size=(n, 6, 6)).astype(np.uint8)
    return np.stack([np.asarray(Image.fromarray(s).resize((48, 48), Image.BICUBIC)) for s in small])


def test_preprocess_matches_evaluation_transform():
    imgs = faces(4)
    ours = preprocess_gray(imgs, 0.508443, 0.254844)
    ref = torch.stack([get_eval_transform(0.508443, 0.254844)(Image.fromarray(i)) for i in imgs])
    assert torch.allclose(ours, ref, atol=1e-6)


def test_dhash_finds_near_duplicates_only():
    train = faces(50)
    test = np.stack([train[3],                                              # exact copy
                     np.clip(train[7].astype(int) + 12, 0, 255).astype(np.uint8),   # brightened copy
                     faces(1)[0]])                                          # unrelated image
    dist, idx = min_hamming(dhash64(test), dhash64(train))
    assert dist[0] == 0 and idx[0] == 3
    assert dist[1] <= 3 and idx[1] == 7
    assert dist[2] > 3


def test_min_hamming_matches_brute_force():
    a, b = dhash64(faces(30)), dhash64(faces(40))
    dist, _ = min_hamming(a, b, chunk=7)
    brute = [min(bin(int(x) ^ int(y)).count("1") for y in b) for x in a]
    assert list(dist) == brute


def test_mcnemar_counts_and_bootstrap_are_reproducible():
    y = RNG.integers(0, 7, 500)
    a = np.where(RNG.random(500) < 0.5, y, (y + 1) % 7)
    b = np.where(RNG.random(500) < 0.7, y, (y + 1) % 7)
    mc = mcnemar_exact(y, a, b)
    assert mc["a_right_b_wrong"] == int(np.sum((a == y) & (b != y)))
    assert mc["a_wrong_b_right"] == int(np.sum((a != y) & (b == y)))
    first = bootstrap_ci(y, {"a": a, "b": b}, n_boot=50, seed=1)
    second = bootstrap_ci(y, {"a": a, "b": b}, n_boot=50, seed=1)
    assert first == second
    point, low, high = first[("b - a", "accuracy")]
    assert low <= point <= high


def test_perturbations_keep_shape_and_type():
    imgs = faces(5)
    for kind in PERTURBATIONS:
        out = perturb(imgs, kind)
        assert out.shape == imgs.shape and out.dtype == np.uint8
    assert np.array_equal(perturb(imgs, "clean"), imgs)
    assert np.array_equal(perturb(imgs, "occlusion"), perturb(imgs, "occlusion"))   # fixed seed


def test_temperature_never_changes_the_prediction():
    probs = torch.softmax(torch.randn(3, 100, 7), dim=2).numpy()
    dep = {"temperature": 1.7}
    assert np.array_equal(deployed_probs(dep, probs).argmax(1),
                          deployed_probs(dep, probs, calibrated=False).argmax(1))


def test_tampered_checkpoint_is_detected(tmp_path, monkeypatch):
    import src.deployment as deployment_module
    ckpt = tmp_path / "models" / "m.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"original weights")
    monkeypatch.setattr(deployment_module, "PROJECT_ROOT", tmp_path)
    dep = {"checkpoints": [{"seed": 42, "path": "models/m.pt", "sha256": sha256_of_file(ckpt)}]}
    assert verify_checkpoints(dep)[0][3]
    ckpt.write_bytes(b"changed weights")
    assert not verify_checkpoints(dep)[0][3]
