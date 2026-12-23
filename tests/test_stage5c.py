#Run : python -m pytest -q

import sys
import numpy as np
from pathlib import Path
import pytest
import torch
from PIL import Image

PROJECT_ROOT= Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import DEFAULT_CONFIG, build_optimizer, build_scheduler, merge_dicts
from src.config import load_config
from src.dataset import compute_class_weights, get_train_transform
from src.inference import apply_temperature, expected_calibration_error, fit_temperature
from src.models import build_model, count_parameters

STAGE5C=["c0_vggbn", "c1_vggbn_head_dropout", "c2_vggbn_sqrt_weights", "c3_vggbn_robust_aug"]

def full_config(name):
    return merge_dicts(DEFAULT_CONFIG, load_config(PROJECT_ROOT/"configs"/f"{name}.yaml"))

def test_fer_vgg_output_and_size():
    model= build_model({"name": "fer_vgg"})
    assert model(torch.zeros(4,1,48,48)).shape == (4,7)
    assert count_parameters(model) == 4_689_735

def test_fer_vgg_rejects_fer_cnn_options():
    with pytest.raises(ValueError):
        build_model({"name": "fer_vgg", "conv_dropout": 0.25})


def test_variants_differ():
    c0=full_config("c0_vggbn")
    for n in STAGE5C[1:]:
        cfg= full_config(n)
        same= lambda a, b: (a.lower() == b.lower()) if isinstance(a, str) and isinstance(b, str) else a == b   # adamW = adamw
        changes= [(section, key) for section in ("data","model", "training") for key in c0[section] if not same(c0[section][key], cfg[section][key])]
        assert len(changes) == 1, (n, changes)


def test_sqrt_class_weights():
    labels= np.array([0] * 400 + [1] * 40 + [2] * 400 + [3] * 700 + [4] * 500 + [5] * 480 + [6] * 300)
    bal= compute_class_weights(labels, "balanced").numpy()
    soft= compute_class_weights(labels, "sqrt").numpy()
    counts= np.bincount(labels)
    assert np.isclose(np.sum(soft*counts)/len(labels), 1.0)
    assert soft.argmax() == bal.argmax() ==1
    assert soft.max()/soft.min() < bal.max()/bal.min()


def test_robust_aug_shape():
    img= Image.fromarray(np.random.randint(0, 255, (48,48), dtype=np.uint8))
    out= get_train_transform(0.5,0.25,"robust")(img)
    assert out.shape == (1,48,48)


def test_warmup_cosine():
    cfg= full_config("c0_vggbn")["training"]
    model= torch.nn.Linear(2,2)
    opt = build_optimizer(model, cfg)
    schedule = build_scheduler(opt, cfg)
    lrs=[]

    for _ in range(cfg["epochs"]):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        schedule.step()
    assert np.isclose(lrs[0], 0.1*cfg["learning_rate"])
    assert np.isclose(lrs[cfg["warmup_epochs"]], cfg["learning_rate"])
    assert lrs[-1] < 0.01 * cfg["learning_rate"]


def test_temp_scaling():
    rng= np.random.default_rng(0)
    logits= rng.normal(0, 3, size=(5000, 7))
    true_prob=torch.softmax(torch.tensor(logits/2.0), dim=1).numpy()
    y= np.array([rng.choice (7, p=p) for p in true_prob])
    overconfident= torch.softmax(torch.tensor(logits), dim=1).numpy()
    t = fit_temperature(overconfident, y)
    assert 1.8<t<2.2
    assert (apply_temperature(overconfident, t).argmax(1)==overconfident.argmax(1)).all()
    assert expected_calibration_error(apply_temperature(overconfident, t),y) < expected_calibration_error(overconfident,y)
    