#frozen final model - load, integrity chekc and pred

import hashlib
from pathlib import Path
import numpy as np
import torch
import yaml

from src.config import CONFIGS_DIR, PROJECT_ROOT, resolve_path
from src.inference import apply_temperature
from src.models import load_model_from_checkpoint

DEPLOYMENT_YAML= CONFIGS_DIR/"deployment.yaml"

def sha256_of_file(path)-> str:
    digest=hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1<<20), b""):
            digest.update(block)
        return digest.hexdigest().upper()

def load_deployment(path=DEPLOYMENT_YAML)-> dict:
    path=Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found-scripts/freeze_final_model.yaml fisrt")
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)

def  verify_checkpoints(deployment: dict) -> list:
    report=[]
    for item in deployment["ccheckpoints"]:
        path=PROJECT_ROOT/item["path"]
        actual= sha256_of_file(path) if path.exists() else None
        report.append((item["path"], item["sha256"], actual, actual==item["sha256"]))
    return report


def load_ensemble(deployment: dict, device, verify:bool=True):
    if verify:
        bad=[r for r in verify_checkpoints(deployment) if not r[3]]
        if bad:
            details ="; ".join(f"{p}: expected {e[:12]}..., found {a[:12] + '...' if a else 'missing'}"
                               for p, e, a, _ in bad)

            raise RuntimeError(f"Froxen checkpoint check failed- {details}")
    models= [load_model_from_checkpoint(PROJECT_ROOT/item["path"], device)[0] for item in deployment['checkpoints']]
    return models


def preprocess_gray(images_uint8: np.ndarray, mean: float, std: float)->torch.Tensor:
    x= torch.from_numpy(np.ascontiguousarray(images_uint8)).float().div_(255.0)
    return ((x-mean)/std).unsqueeze(1)






@torch.no_grad()
def predict_probs_per_model(models, x:torch.Tensor, device, batch_size:int=256) -> np.ndarray:
    outputs=[]
    for model in models:
        model.eval()
        parts=[torch.softmax(model(x[i:i + batch_size].to(device)), dim=1).cpu().numpy()
               for i in range(0, len(x), batch_size)]

        outputs.append(np.concatenate(parts))
    return np.stack(outputs)


def deployed_probs(deployment: dict, per_model_probs: np.ndarray, calibarated:bool=True)->np.ndarray:
    probs=per_model_probs.mean(axis=0)
    if calibarated and deployment.get("temperature"):
        probs=apply_temperature(probs, float(deployment["temperature"]))
    return probs
