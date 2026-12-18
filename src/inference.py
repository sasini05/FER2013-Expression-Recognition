"""
inference.py
------------
Prediction helpers shared by Stage 5C post-processing (validation only), the locked
test evaluation (Phase 6) and the webcam app (Phase 7).

  * Flip averaging (test-time augmentation): average the class probabilities of an
    image and its mirror image. Expressions are left-right symmetric, and training
    already used random flips, so both views are equally valid inputs.
  * Seed ensemble: average the class probabilities of several trained models.
  * Temperature scaling: divide log-probabilities by one number T fitted on the
    validation set, so that confidence matches accuracy (calibration). It never
    changes which class is predicted, so accuracy and macro-F1 are unchanged.
  * Expected calibration error (ECE): how far confidence is from accuracy, on average.
"""

import numpy as np
import torch


@torch.no_grad()
def predict_probs(model, loader, device, flip: bool = False):
    """Class probabilities for every image in a loader.

    Returns (probabilities [N, C], true labels [N]). With flip=True the probabilities of
    each image and its horizontally mirrored copy are averaged.
    """
    model.eval()
    all_prob, all_true = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        prob = torch.softmax(model(images), dim=1)
        if flip:
            prob = (prob + torch.softmax(model(torch.flip(images, dims=[3])), dim=1)) / 2
        all_prob.append(prob.cpu().numpy())
        all_true.append(labels.numpy())
    return np.concatenate(all_prob), np.concatenate(all_true)


def apply_temperature(prob: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale probabilities with temperature T (T > 1 = less confident, T < 1 = more)."""
    logp = np.log(np.clip(prob, 1e-12, 1.0)) / temperature
    logp -= logp.max(axis=1, keepdims=True)
    scaled = np.exp(logp)
    return scaled / scaled.sum(axis=1, keepdims=True)


def negative_log_likelihood(prob: np.ndarray, y_true: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(prob[np.arange(len(y_true)), y_true], 1e-12, 1.0))))


def fit_temperature(prob: np.ndarray, y_true: np.ndarray, low: float = 0.25, high: float = 5.0) -> float:
    """Temperature that minimises the negative log-likelihood (grid search, then refine)."""
    grid = np.arange(low, high + 1e-9, 0.01)
    losses = [negative_log_likelihood(apply_temperature(prob, t), y_true) for t in grid]
    best = grid[int(np.argmin(losses))]
    fine = np.arange(max(low, best - 0.01), min(high, best + 0.01) + 1e-9, 0.001)
    losses = [negative_log_likelihood(apply_temperature(prob, t), y_true) for t in fine]
    return round(float(fine[int(np.argmin(losses))]), 3)


def expected_calibration_error(prob: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """ECE: weighted mean |accuracy - confidence| over equal-width confidence bins."""
    confidence = prob.max(axis=1)
    correct = prob.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)
