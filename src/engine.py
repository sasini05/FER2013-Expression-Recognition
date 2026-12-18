"""
engine.py
---------
Training and evaluation loops shared by every experiment.
"""

import numpy as np
import torch

from src.metrics import compute_metrics


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None) -> dict:
    """Train for one pass over the training data; return mean loss and accuracy.

    Note: these training metrics are measured while dropout/augmentation are active.
    scaler: a torch.amp.GradScaler to train with mixed precision on a GPU (Stage 5C);
            None = ordinary full-precision training (all Stage 5A/5B runs).
    """
    model.train()
    total_loss, total_correct, total_seen = 0.0, 0, 0
    use_amp = scaler is not None

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)   # 1. clear old gradients
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)             # 2. forward pass (logits)
            loss = criterion(outputs, labels)   # 3. compute loss
        if use_amp:
            scaler.scale(loss).backward()       # 4. back-propagate (scaled to avoid underflow)
            scaler.step(optimizer)              # 5. update weights
            scaler.update()
        else:
            loss.backward()                     # 4. back-propagate
            optimizer.step()                    # 5. update weights

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_seen += batch_size

    return {"loss": total_loss / total_seen, "accuracy": total_correct / total_seen}


@torch.no_grad()
def predict(model, loader, criterion, device):
    """Run the model over a loader without updating it.

    Returns: (mean loss, true labels, predicted labels, class probabilities)
    """
    model.eval()                                # disables dropout, uses BN running statistics
    total_loss, total_seen = 0.0, 0
    all_true, all_prob = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * labels.size(0)
        total_seen += labels.size(0)
        all_true.append(labels.cpu().numpy())
        all_prob.append(torch.softmax(outputs, dim=1).cpu().numpy())

    y_true = np.concatenate(all_true)
    y_prob = np.concatenate(all_prob)
    y_pred = y_prob.argmax(axis=1)
    return total_loss / total_seen, y_true, y_pred, y_prob


def evaluate(model, loader, criterion, device):
    """Predict and compute metrics. Returns (metrics dict, y_true, y_pred, y_prob)."""
    loss, y_true, y_pred, y_prob = predict(model, loader, criterion, device)
    metrics = {"loss": float(loss), **compute_metrics(y_true, y_pred)}
    return metrics, y_true, y_pred, y_prob
