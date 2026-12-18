"""
benchmark_inference.py
----------------------
Stage 5C: measure model inference time per face on THIS computer's CPU (run it on the
laptop that will run the webcam app). No trained weights or images are needed: speed
depends only on the architecture.

Times one 48x48 face for: a single model, single + flip averaging, an ensemble of
3 models, and ensemble + flip. Face detection is NOT included; the Stage 5C rule
requires model inference <= 25 ms per face, leaving time for detection and drawing.

Usage (from the project root):
    python scripts/benchmark_inference.py --configs configs/final_no_dropout.yaml configs/c0_vggbn.yaml
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMAGE_SIZE, load_config  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402

LIMIT_MS = 25.0


@torch.no_grad()
def time_ms(models, flip: bool, repeats: int) -> float:
    """Median milliseconds to predict one face (batch of 1, or 2 with the mirrored copy)."""
    face = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE)
    batch = torch.cat([face, torch.flip(face, dims=[3])]) if flip else face
    for _ in range(10):                                   # warm-up
        for model in models:
            model(batch)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        probs = [torch.softmax(model(batch), dim=1).mean(dim=0) for model in models]
        torch.stack(probs).mean(dim=0)
        times.append((time.perf_counter() - start) * 1000)
    return float(pd.Series(times).median())


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU inference time per face.")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()

    print(f"CPU threads: {torch.get_num_threads()} | limit: {LIMIT_MS:.0f} ms per face (model only)")
    rows = []
    for path in args.configs:
        cfg = load_config(path)
        models = [build_model(cfg["model"]).eval() for _ in range(3)]
        for option, n_models, flip in [("single", 1, False), ("single+flip", 1, True),
                                       ("ensemble", 3, False), ("ensemble+flip", 3, True)]:
            ms = time_ms(models[:n_models], flip, args.repeats)
            rows.append({"config": cfg["experiment_name"], "params": count_parameters(models[0]),
                         "option": option, "ms_per_face": round(ms, 2),
                         "model_only_fps": round(1000 / ms, 1), "within_limit": ms <= LIMIT_MS})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
