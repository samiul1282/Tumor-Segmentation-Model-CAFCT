import torch
from torch.utils.data import DataLoader
from train import train_one_epoch, validate
from utils import DiceBCELoss, save_ckpt
from model import Modified_CAFCTNet   # <-- import your model here

# Replace with your dataset
from your_dataset import LiverDataset  


def run_training():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -----------------------------
    # Hyperparameters
    # -----------------------------
    LR = 1e-4
    EPOCHS = 50
    BATCH_SIZE = 4

    # -----------------------------
    # Dataset + Loaders
    # -----------------------------
    train_ds = LiverDataset(split="train")
    val_ds   = LiverDataset(split="val")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # -----------------------------
    # Model + Loss + Optimizer
    # -----------------------------
    model = CAFCTNet().to(device)
    loss_fn = DiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_dice = 0

    # -----------------------------
    # Training Loop
    # -----------------------------
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_dice = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device
        )

        val_loss, val_dice, val_iou = validate(
            model, val_loader, loss_fn, device
        )

        print(f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Dice:   {val_dice:.4f} | IoU: {val_iou:.4f}")

        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            save_ckpt(model, optimizer, epoch, "best_model.pth")


if __name__ == "__main__":
    run_training()
