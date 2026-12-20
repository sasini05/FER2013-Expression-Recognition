"""
deployment.py
-------------
The frozen final model: loading, integrity checks and prediction.

configs/deployment.yaml (written by scripts/freeze_final_model.py) names the selected
configuration, its checkpoints in models/ with their SHA-256 hashes, the inference option
and the temperature. Phase 6 (scripts/evaluate_test.py) and Phase 7 (the webcam app) both
load the model through this module, so they use exactly the same files and preprocessing.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import yaml

from src.config import CONFIGS_DIR, PROJECT_ROOT, resolve_path
from src.inference import apply_temperature
from src.models import load_model_from_checkpoint

DEPLOYMENT_YAML = CONFIGS_DIR / "deployment.yaml"


def sha256_of_file(path) -> str:
    """SHA-256 of a file, read in 1 MB blocks (upper case, like PowerShell's Get-FileHash)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_deployment(path=DEPLOYMENT_YAML) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run scripts/freeze_final_model.py first.")
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def verify_checkpoints(deployment: dict) -> list:
    """Return [(path, expected_hash, actual_hash_or_None, ok)] for every frozen checkpoint."""
    report = []
    for item in deployment["checkpoints"]:
        path = PROJECT_ROOT / item["path"]
        actual = sha256_of_file(path) if path.exists() else None
        report.append((item["path"], item["sha256"], actual, actual == item["sha256"]))
    return report


def load_ensemble(deployment: dict, device, verify: bool = True):
    """Load every frozen checkpoint. Stops if a file is missing or its hash differs."""
    if verify:
        bad = [r for r in verify_checkpoints(deployment) if not r[3]]
        if bad:
            details = "; ".join(f"{p}: expected {e[:12]}..., found {a[:12] + '...' if a else 'missing'}"
                                for p, e, a, _ in bad)
            raise RuntimeError(f"Frozen checkpoint check failed - {details}")
    models = [load_model_from_checkpoint(PROJECT_ROOT / item["path"], device)[0]
              for item in deployment["checkpoints"]]
    return models


def preprocess_gray(images_uint8: np.ndarray, mean: float, std: float) -> torch.Tensor:
    """(N, 48, 48) uint8 grayscale faces -> normalised (N, 1, 48, 48) float tensor.

    Identical to the evaluation transform (ToTensor divides by 255, then Normalize), so a
    face prepared here is seen exactly as the validation and test images were.
    """
    x = torch.from_numpy(np.ascontiguousarray(images_uint8)).float().div_(255.0)
    return ((x - mean) / std).unsqueeze(1)


@torch.no_grad()
def predict_probs_per_model(models, x: torch.Tensor, device, batch_size: int = 256) -> np.ndarray:
    """Class probabilities of every model: array (n_models, N, n_classes)."""
    outputs = []
    for model in models:
        model.eval()
        parts = [torch.softmax(model(x[i:i + batch_size].to(device)), dim=1).cpu().numpy()
                 for i in range(0, len(x), batch_size)]
        outputs.append(np.concatenate(parts))
    return np.stack(outputs)


def deployed_probs(deployment: dict, per_model_probs: np.ndarray, calibrated: bool = True) -> np.ndarray:
    """Combine per-model probabilities as the deployment says (ensemble = average).

    calibrated=True applies the frozen temperature: it changes confidence values only,
    never which class is predicted.
    """
    probs = per_model_probs.mean(axis=0)
    if calibrated and deployment.get("temperature"):
        probs = apply_temperature(probs, float(deployment["temperature"]))
    return probs
