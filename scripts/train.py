#train and validate - one experiment defined by YAML confg file
# local smoke test(doesnt load test set) -  check pipeline works
    #Run: python scripts/train.py --config configs/baseline.yaml --smoke-test

# full training on colab
    #Run: python scripts/train.py --config configs/baseline.yaml --seed 42 
    #    --data-dir /content/data/fer2013 
    #    --runs-dir /content/drive/MyDrive/PUSL3123_FER/runs

import argparse
import copy
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torchvision
import yaml
from torch import nn

PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES, RUNS_DIR, SEED, load_config, resolve_path
from src.dataset import (compute_class_weights, create_train_val_loaders, load_norm_stats, split_fingerprint)
from src.engine import evaluate, train_one_epoch
from src.metrics import compute_confusion_matrix, per_class_metrics,  top_confusions
from src.models import build_model, count_parameters, load_model_from_checkpoint
from src.plots import plot_confusion_matrix, plot_training_curves, save_figure
from src.utils import ensure_dir, get_device, save_json, set_seed

DEFAULT_CONFIG={
    "experiment_name": None,
    "description": "",
    "seed": SEED,
    "data": {"data_dir": "data/fer2013", "batch_size":64, "num_workers":2, "augmentation": "none"},
    "model": {"name", "fer_cnn"},
    "training": {
        "epochs": 40, "optimizer":"adam", "learning_rate":0.001, "weight_decay": 0.0,"momentum":0.9, "scheduler":"none", "class_weights":False, "early_stopping_patience": None,
        "warmup_epochs":0, "label_smoothing": 0.0, "amp":False,
    },
}

SMOKE_TEST={"max_per_class":20, "epochs":2}


#configuration
def merge_dicts(default: dict, override: dict)-> dict:
    """Recursively defaults with val in config file"""
    merged=copy.deepcopy(default)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(merged.get(key),dict):
            merged[key]=merge_dicts(merged[key],val)
        else:
            merged[key]=val
    return merged

def prepare_config(args)-> dict:
    "Load YAML config apply defaults.."
    cfg=merge_dicts(DEFAULT_CONFIG, load_config(args.config))
    if not cfg["experiment_name"]:
        raise ValueError("The config file must define 'experiment_name' ")
    if args.seed is not None:
        cfg["seed"]=args.seed
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    if args.smoke_test:
        cfg["experiment_name"] += "_smoke"
        cfg["training"]["epochs"] = SMOKE_TEST["epochs"]
        cfg["data"]["num_workers"]=0
    return cfg


def build_optimizer(model, train_cfg: dict):
    name=train_cfg["optimizer"].lower()
    lr,wd=train_cfg["learning_rate"], train_cfg["weight_decay"]

    if name=="adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name=="adamW":
            return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name=="sgd":
            return torch.optim.SGD(model.parameters(), lr=lr, momentum=train_cfg["momentum"], weight_decay=wd)
    raise ValueError(f"Unknown optimizer '{name}' Allowed- ada,/adamw/sgd")

#lr scheduler
def build_scheduler(optimizer, train_cfg: dict):
    name=train_cfg["scheduler"].lower()
    warmup=int(train_cfg.get("warmup_epochs", 0) or 0)
    if warmup and name != "cosine":
        raise ValueError("warmup_epochs is only supported - cosine scheduler")
    if name== "none":
         return None
    if name == "cosine":
        if not warmup:
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
        warm= torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
        cosine= torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"]-warmup)
        return torch.optim.lr_scheduler.SequentialLR(optimizer, [warm, cosine], milestones=[warmup])

    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=train_cfg.get("step_size", 10), gamma=train_cfg.get("gamma", 0.1))
    if name== "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    raise ValueError(f"Unknown scheduler '{name}' Allowed only - none/cosine/step/plateau")

def  env_info(device)-> dict:
    return{
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type=="cuda" else None,
        "split_fingerprint": split_fingerprint(),
        "started": datetime.now().isoformat(timespace="seconds")
    }


def main() -> None:
    parser=argparse.ArgumentParser(description="Train one FER2013 experiment")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument("--data-dir", default=None, help="Override data/ - on colab")
    parser.add_argument("--runs-dir", default=None, help="Where run folders are saved")
    parser.add_argument("--smoke-test", action="store_true", help="Quick pipeline check")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing finished run")
    args=parser.parse_args()

    cfg=prepare_config(args)
    seed=cfg["seed"]
    set_seed(seed)
    device=get_device()

    default_runs=RUNS_DIR/"smoke_tests" if args.smoke_test else RUNS_DIR
    runs_dir=resolve_path(args.runs_dir) if args.runs_dir else default_runs
    run_name= f"{cfg['experiment_name']}_seed{seed}"
    run_dir=runs_dir/run_name
    if (run_dir/"metrics.json").exists() and not args.overwrite:
        sys.exist(f"Run '{run_name}' already finished in {run_dir}\n"
                  f"Use --overwrite to replace it/ or choose different seed --seed")
    ensure_dir(run_dir)

    print("="*70)
    print(f"Experiment  : {run_name}")
    print(f"Description : {cfg['description']}")
    print(f"Device      : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"Output      : {run_dir}")
    print(f"Split       : {split_fingerprint()}")
    print("="*70)

    env=env_info(device)
    with open(run_dir/ "config.yaml", "w", encoding="utf-8", newline="\n") as file:
        yaml.safe_dump(cfg, file, sort_keys=False)

    max_per_class= SMOKE_TEST["max_per_class"] if args.smoke_test else None
    train_loader, val_loader= create_train_val_loaders(cfg["data"], seed=seed, max_per_class=max_per_class)

    mean, std = load_norm_stats()

    model=build_model(cfg["model"]). to(device)
    n_para=count_parameters(model)

    with open(run_dir/"model_summary.txt", "w", encoding="utf-8", newline="\n") as file"
        file.write(f"{model}\n\nTrainable parameters: {n_para:,}\n")
    print(f"Model: {n_para:,} trainable parameters")

    train_cfg=cfg["training"]
    wgt_mode= train_cfg["class_weights"]
    if wgt_mode is True:
        wgt_mode="balanced"
    class_weights=None

    if wgt_mode:
        class_weights=compute_class_weights(train_loader.dataset.labels, mode=wgt_mode).to(device)
        print(f"CLass weights ({wgt_mode}):",{c: round(w,3) for c, w in zip(CLASS_NAMES, class_weights.tolist())})
    label_smooth= float(train_cfg.get("label smoothing", 0.0) or 0.0)
    if label_smooth:
        print(f"Lable smoothing: {label_smooth}")
    tr_criterion= nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smooth)
    eval_criterion = nn.CrossEntropyLoss()
    optim= build_optimizer(model, train_cfg)
    scheduler= build_scheduler(optim, train_cfg)
    scaler= torch.amp.GradScaler("cuda") if train_cfg.get("amp") and device.type == "cuda" else None
    if train_cfg.get("amp"):
        print("Mixed precison:", "on" if scaler is not None else "off(no GPU)")

    epochs= train_cfg["epochs"]
    patience= train_cfg["early_stopping_patience"]
    best_f1, best_epoch, epochs_without_improvement= -1.0, 0, 0
    history=[]
    start_time=time.time()

    for e in range(1, e+1):
        epoch_start= time.time()
        current_lr= optim.param_groups[0]["lr"]
        train_stats= train_one_epoch(model, train_loader, tr_criterion, optim, device, scaler=scaler)
        val_stats,_,_,_ = evaluate(model, val_loader, eval_criterion, device)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_stats["macro_f1"])
            else:
                scheduler.step()
        history.append({
            "epoch": e,
            "train_loss": train_stats["loss"], "train_accuracy": train_stats["accuracy"],
            "val_loss": val_stats["loss"], "val_accuracy": val_stats["accuracy"], "val_macro_f1": val_stats["macro_f1"],
            "learning_rate": current_lr, "epoch_seconds":round(time.time()-epoch_start, 2),
        })

        pd.DataFrame(history).to_csv(run_dir/"history.csv", index=False, lineterminator="\n")


        improved=val_stats["macro_f1"]> best_f1
        if improved:
            best_f1, best_epoch, epochs_without_improvement= val_stats["macro_f1"], e, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": cfg["model"],
                "class_names": CLASS_NAMES,
                "norm_stats": {"mean": mean, "std": std},
                "experiment_name": cfg["experiment_name"],
                "seed": seed,
                "epoch": e,
                "val_macro_f1": val_stats["macro_f1"],
            }, run_dir/"best.pt")

        else:
            epochs_without_improvement +=1

        print(f"Epoch {e:02d}/{e}) | "
                f"train loss {train_stats["loss"]:.4f} acc {train_stats["accuracy"]:.4f} | "
                f"val loss {val_stats["loss"]:.4f} acc {val_stats["accuracy"]:.4f} | "
                f"macro-F1 {val_stats["macro_f1"]:.4f} | lr {current_lr:.1e} | "
                f"{history[-1]['epoch']:.1f}s" + (" *best*" if improved else ""))

        if patience is not None and epochs_without_improvement >=patience:
            print(f"Eaarly stopping: no improvement for {patience} epochs")
            break

    training_minutes=(time.time()-start_time)/60
    best_model, _=load_model_from_checkpoint(run_dir/"best.pt", device)
    val_metrics, y_true, y_pred, y_prob = evaluate(best_model, val_loader, eval_criterion, device)
    best_row= history[best_epoch-1]
    save_json({
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "selection_metric": "validation macro_f1",
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "num_parameters": n_para,
        "training_minutes": round(training_minutes, 2),
        "val": val_metrics,
        "train_at_best_epoch": {"loss": best_row["train_loss"], "accuracy": best_row["train_accuracy"]},
        "generalisation_gap_accuracy": round(best_row["train_accuracy"]- val_metrics["accuracy"], 4),

    }, run_dir/"metrics.json")

    per_class_metrics(y_true, y_pred).to_csv(run_dir/"per_class_metrics.csv", lineterminator="\n")
    top_confusions(y_true, y_pred).to_csv(run_dir/"top_confusion.csv", index=False, lineterminator="\n")

    predictions=pd.DataFrame({
        "path": val_loader.dataset.paths,
        "true_label": [CLASS_NAMES[i] for i in y_true],
        "pred_label": [CLASS_NAMES[i] for i in y_pred],
        "confidence": y_prob.max(axis=1).round(4),
    })

    for idx, name in enumerate(CLASS_NAMES):
        predictions[f"prob_{name}"] = y_prob[:, idx].round(4)
    predictions.to_csv(run_dir/"val_predictions.csv", index=False, lineterminator="/n")


    history_df=pd.DataFrame(history)
    figures={
        "training_curves.png": plot_training_curves(history_df, best_epoch, title=f"Training curve - {run_name}"),
        "confusion_matrix.png": plot_confusion_matrix(compute_confusion_matrix(y_true, y_pred), title=f"Validation confusion matrix - {run_name}"),
        "confusion_matrix_normalised.png": plot_confusion_matrix(compute_confusion_matrix(y_true, y_pred, normalize=True), title=f"Validation confusion matrix (row-normalised) - {run_name}", normalized=True),
    }

    for filename, fig in figures.items():
        save_figure(fig, run_dir/filename)
        plt.close(fig)

    env["finished"]=datetime.now().isoformat(timespec="seconds")
    save_json(env, run_dir/"environment.json")

    print("=" * 70)
    print(f"Finished {run_name} in {training_minutes:.1f} min | best epoch {best_epoch}/{len(history)}")
    print(f"Validation (best checkpoint): accuracy{val_metrics['accuracy']:.4f} | "
            f"macro-P {val_metrics['macro_precision']:.4f} | macro-R {val_metrics['macro_recall']:.4f} | "
            f"macro-F1 {val_metrics['macro_f1']:.4f}")
    print(f"Results saved to {run_dir}")
    print("="*70)


if __name__=="__main__":
    main()