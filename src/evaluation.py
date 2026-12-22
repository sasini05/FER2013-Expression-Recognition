"""
evaluation.py
-------------
Helpers for the frozen-model check and the one-time test evaluation (Phase 6):
image loading, near-duplicate hashing, bootstrap confidence intervals, McNemar's test
and the pre-registered robustness perturbations.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.stats import binomtest

from src.metrics import compute_metrics

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def load_gray_images(rel_paths, data_dir) -> np.ndarray:
    """Read images as (N, 48, 48) uint8 grayscale, exactly as FERDataset does."""
    data_dir = Path(data_dir)
    return np.stack([np.asarray(Image.open(data_dir / p).convert("L"), dtype=np.uint8) for p in rel_paths])


def pixel_md5(pixels: np.ndarray) -> str:
    """Same exact-duplicate hash as scripts/make_splits.py (pixels + shape)."""
    import hashlib
    return hashlib.md5(pixels.tobytes() + str(pixels.shape).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Near-duplicates: difference hash (dHash) + Hamming distance
# ---------------------------------------------------------------------------
def dhash64(images: np.ndarray) -> np.ndarray:
    """64-bit difference hash per image: resize to 9x8, compare neighbouring pixels.

    Small shifts, brightness changes and re-compression barely change it, so images whose
    hashes differ in only a few bits are near-identical.
    """
    hashes = np.empty(len(images), dtype=np.uint64)
    weights = (1 << np.arange(64, dtype=np.uint64))
    for i, img in enumerate(images):
        small = np.asarray(Image.fromarray(img).resize((9, 8), Image.BILINEAR), dtype=np.int16)
        bits = (small[:, 1:] > small[:, :-1]).flatten().astype(np.uint64)
        hashes[i] = np.sum(bits * weights, dtype=np.uint64)
    return hashes


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def min_hamming(query: np.ndarray, reference: np.ndarray, chunk: int = 256):
    """For each query hash: (smallest Hamming distance to any reference hash, its index)."""
    ref_bytes = reference.view(np.uint8).reshape(-1, 8)
    best_d = np.empty(len(query), dtype=np.int16)
    best_i = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk):
        q = query[start:start + chunk]
        xor = (q[:, None] ^ reference[None, :]).view(np.uint8).reshape(len(q), len(reference), 8)
        dist = _POPCOUNT[xor].sum(axis=2, dtype=np.int16)
        best_i[start:start + len(q)] = dist.argmin(axis=1)
        best_d[start:start + len(q)] = dist.min(axis=1)
    del ref_bytes
    return best_d, best_i


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(y_true, preds: dict, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs for accuracy and macro-F1 of each model, plus paired differences.

    preds = {"name": predicted labels}. The same resampled images are used for every model,
    so the difference between two models is a paired comparison.
    """
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    names = list(preds)
    samples = {n: {"accuracy": [], "macro_f1": []} for n in names}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        for n in names:
            m = compute_metrics(y_true[idx], np.asarray(preds[n])[idx])
            samples[n]["accuracy"].append(m["accuracy"])
            samples[n]["macro_f1"].append(m["macro_f1"])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {}
    for n in names:
        point = compute_metrics(y_true, preds[n])
        for metric in ("accuracy", "macro_f1"):
            s = np.array(samples[n][metric])
            out[(n, metric)] = (point[metric], np.percentile(s, lo), np.percentile(s, hi))
    if len(names) == 2:
        a, b = names
        for metric in ("accuracy", "macro_f1"):
            d = np.array(samples[b][metric]) - np.array(samples[a][metric])
            point = compute_metrics(y_true, preds[b])[metric] - compute_metrics(y_true, preds[a])[metric]
            out[(f"{b} - {a}", metric)] = (point, np.percentile(d, lo), np.percentile(d, hi))
    return out


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: do models A and B make errors on different numbers of images?"""
    y_true = np.asarray(y_true)
    a_ok, b_ok = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    only_a = int(np.sum(a_ok & ~b_ok))       # A right, B wrong
    only_b = int(np.sum(~a_ok & b_ok))       # A wrong, B right
    n = only_a + only_b
    p = binomtest(only_b, n, 0.5).pvalue if n > 0 else 1.0
    return {"a_right_b_wrong": only_a, "a_wrong_b_right": only_b, "p_value": float(p)}


# ---------------------------------------------------------------------------
# Robustness perturbations (pre-registered; applied to uint8 48x48 images)
# ---------------------------------------------------------------------------
def perturb(images: np.ndarray, kind: str, seed: int = 42, fill: int = 130) -> np.ndarray:
    """Return a perturbed copy. Kinds: dark, bright, low_contrast, blur, occlusion."""
    x = images.astype(np.float32)
    if kind == "dark":
        x = x * 0.6
    elif kind == "bright":
        x = x * 1.4
    elif kind == "low_contrast":
        mean = x.mean(axis=(1, 2), keepdims=True)
        x = mean + (x - mean) * 0.6
    elif kind == "blur":
        return np.stack([np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(1.0)))
                         for img in images]).astype(np.uint8)
    elif kind == "occlusion":
        # a 24x24 square (25% of the face) at a random position, filled with mid-grey
        rng = np.random.default_rng(seed)
        out = images.copy()
        for img in out:
            r, c = rng.integers(0, 48 - 24 + 1, size=2)
            img[r:r + 24, c:c + 24] = fill
        return out
    elif kind != "clean":
        raise ValueError(f"Unknown perturbation '{kind}'")
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


PERTURBATIONS = ["clean", "dark", "bright", "low_contrast", "blur", "occlusion"]
