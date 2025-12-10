# utils.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# -------------------------
# Dice Coefficient
# -------------------------
def dice_coef(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    intersection = (pred * target).sum()
    dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice


# -------------------------
# Dice + BCE Loss
# -------------------------
class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        dice_loss = 1 - dice_coef(pred, target)
        return bce_loss + dice_loss


# -------------------------
# IoU (Jaccard)
# -------------------------
def iou_score(pred, target, threshold=0.5):
    pred = torch.sigmoid(pred) > threshold
    target = target.bool()
    intersection = (pred & target).float().sum()
    union = (pred | target).float().sum()
    return (intersection + 1e-6) / (union + 1e-6)


# -------------------------
# Save checkpoint
# -------------------------
def save_ckpt(model, optimizer, epoch, path="checkpoint.pth"):
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict()
    }, path)
    print(f"Checkpoint saved: {path}")


# -------------------------
# Load checkpoint
# -------------------------
def load_ckpt(model, optimizer, path):
    data = torch.load(path)
    model.load_state_dict(data["model_state"])
    optimizer.load_state_dict(data["optimizer_state"])
    print(f"Loaded checkpoint from {path}")
    return data["epoch"]
