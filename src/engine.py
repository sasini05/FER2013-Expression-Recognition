#train and eval loops shared by experiments

import numpy as np
import torch
from src.metrics import compute_metrics

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None) ->dict:
    model.train()
    total_loss, total_correct, total_seen=0.0, 0, 0
    use_amp=scaler is not None
    for images, labels in loader:
        images=images.to(device, non_blocking=True)
        labels=labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs=model(images)
            loss=criterion(outputs, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()
            optimizer.step()

        batch_size=labels.size(0)
        total_loss+=loss.item() *batch_size
        total_correct += (outputs.argmax(dim=1)==labels).sum().item()
        total_seen+= batch_size

    return {"loss": total_loss/total_seen, "accuracy":total_correct/total_seen}




@torch.no_grad()
def predict(model, loader, criterion, device):
    model.eval()
    total_loss, total_seen = 0.0, 0
    all_true, all_prob=[],[]

    for images, labels in loader:
        images=images.to(device, non_blocking=True)
        labels=labels.to (device, non_blocking=True)
        outputs=model(images)
        total_loss +=  criterion(outputs, labels).item()*labels.size(0)
        total_seen+= labels.size(0)
        all_true.append(labels.cpu().numpy())
        all_prob.append(torch.softmax(outputs, dim=1).cpu().numpy())

    y_true=np.concatenate(all_true)
    y_prob =  np.concatenate(all_prob)

    y_pred= y_prob.argmax(axis=1)
    return total_loss/total_seen, y_true, y_pred, y_prob

def evaluate(model, loader, criterion, device):
    loss, y_true, y_pred, y_prob= predict(model,loader,criterion,device)
    metrics={"loss": float(loss), **compute_metrics(y_true, y_pred)}
    return metrics, y_true, y_pred, y_prob


