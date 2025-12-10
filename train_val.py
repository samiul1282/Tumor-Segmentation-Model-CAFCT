import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm

from utils import dice_coef, DiceBCELoss, save_ckpt, iou_score


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    epoch_loss = 0
    epoch_dice = 0

    loop = tqdm(loader, desc="Training", leave=False)

    for imgs, masks in loop:
        imgs = imgs.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = loss_fn(preds, masks)

        loss.backward()
        optimizer.step()

        dice = dice_coef(preds, masks).item()
        epoch_loss += loss.item()
        epoch_dice += dice

        loop.set_postfix({"loss": loss.item(), "dice": dice})

    return epoch_loss / len(loader), epoch_dice / len(loader)


def validate(model, loader, loss_fn, device):
    model.eval()
    val_loss = 0
    val_dice = 0
    val_iou = 0

    with torch.no_grad():
        loop = tqdm(loader, desc="Validating", leave=False)
        for imgs, masks in loop:
            imgs = imgs.to(device)
            masks = masks.to(device)

            preds = model(imgs)
            loss = loss_fn(preds, masks)

            dice = dice_coef(preds, masks).item()
            iou = iou_score(preds, masks)

            val_loss += loss.item()
            val_dice += dice
            val_iou += iou

            loop.set_postfix({"loss": loss.item(), "dice": dice, "IoU": iou})

    return val_loss / len(loader), val_dice / len(loader), val_iou / len(loader)
