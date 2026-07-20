"""
Stage 3 — Train the U-Net on the provided training data, benchmark on the
provided test data, and report accuracy metrics (pixel accuracy, IoU, Dice).

Edit TRAIN_IMAGES_DIR / TRAIN_MASKS_DIR / TEST_IMAGES_DIR / TEST_MASKS_DIR to
match your unzipped dataset's actual folder layout (the task provides separate
train/test data).
"""
import os
import glob
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

from importlib import import_module
unet_mod = import_module("02_unet_model".replace("-", "_")) if False else None
# direct import since filename starts with a digit:
import importlib.util
spec = importlib.util.spec_from_file_location("unet_model", "02_unet_model.py")
unet_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unet_model)
UNet = unet_model.UNet
DiceBCELoss = unet_model.DiceBCELoss

TRAIN_IMAGES_DIR = r"C:\Users\user\Downloads\Conglomerate Concrete Crack Detection\Conglomerate Concrete Crack Detection\Train\images"
TRAIN_MASKS_DIR = r"C:\Users\user\Downloads\Conglomerate Concrete Crack Detection\Conglomerate Concrete Crack Detection\Train\masks"
TEST_IMAGES_DIR = r"C:\Users\user\Downloads\Conglomerate Concrete Crack Detection\Conglomerate Concrete Crack Detection\Test\images"
TEST_MASKS_DIR = r"C:\Users\user\Downloads\Conglomerate Concrete Crack Detection\Conglomerate Concrete Crack Detection\Test\masks"
OUT_DIR = "outputs"
IMG_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 5
LR = 1e-3
UNET_BASE_CHANNELS = 16  # smaller = much faster on CPU (default was 32)

# You have ~9,899 train / 1,096 test images. On a CPU (no GPU), a full U-Net
# epoch over all 9,899 images WILL be slow — 30 epochs at 256x256 could take
# many hours. These settings below are tuned for a FAST first successful run
# (should take a few minutes, not hours) so you can confirm everything works
# before scaling up. Once this works, increase these gradually.
MAX_TRAIN_SAMPLES = 100   # try 100 first; set to None for full 9,899
MAX_TEST_SAMPLES = None     # try 50 first; set to None for full 1,096

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CrackDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size=256, max_samples=None):
        exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")
        self.image_paths = []
        for e in exts:
            self.image_paths.extend(glob.glob(os.path.join(images_dir, e)))
        self.image_paths = sorted(self.image_paths)
        if max_samples is not None:
            self.image_paths = self.image_paths[:max_samples]
        self.masks_dir = masks_dir
        self.img_size = img_size

    def __len__(self):
        return len(self.image_paths)

    def _find_mask(self, image_path):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        for suffix in ["", "_mask", "_label", "_gt"]:
            for ext in [".png", ".jpg", ".tif"]:
                p = os.path.join(self.masks_dir, f"{stem}{suffix}{ext}")
                if os.path.exists(p):
                    return p
        hits = glob.glob(os.path.join(self.masks_dir, f"*{stem}*"))
        return hits[0] if hits else None

    def __getitem__(self, idx):
        ip = self.image_paths[idx]
        mp = self._find_mask(ip)
        img = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size),
                           interpolation=cv2.INTER_NEAREST)
        img = img.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)
        img_t = torch.from_numpy(img).unsqueeze(0)
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        return img_t, mask_t


def compute_metrics(pred_probs, target, threshold=0.5):
    pred = (pred_probs > threshold).float()
    correct = (pred == target).float().sum()
    total = torch.numel(target)
    accuracy = (correct / total).item()

    intersection = (pred * target).sum().item()
    union = ((pred + target) > 0).float().sum().item()
    iou = intersection / union if union > 0 else 1.0

    dice = (2 * intersection) / (pred.sum().item() + target.sum().item() + 1e-6)
    return accuracy, iou, dice


def train():
    train_ds = CrackDataset(TRAIN_IMAGES_DIR, TRAIN_MASKS_DIR, IMG_SIZE,
                             max_samples=MAX_TRAIN_SAMPLES)
    test_ds = CrackDataset(TEST_IMAGES_DIR, TEST_MASKS_DIR, IMG_SIZE,
                            max_samples=MAX_TEST_SAMPLES)
    print(f"Train samples: {len(train_ds)} | Test samples: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = UNet(in_channels=1, out_channels=1, base=UNET_BASE_CHANNELS).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "val_iou": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_batches = len(train_loader)
        for batch_idx, (imgs, masks) in enumerate(train_loader, start=1):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            print(f"  epoch {epoch} batch {batch_idx}/{n_batches} "
                  f"loss={loss.item():.4f}", flush=True)
        train_loss = running_loss / max(len(train_ds), 1)

        model.eval()
        ious = []
        with torch.no_grad():
            for imgs, masks in test_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                probs = torch.sigmoid(model(imgs))
                _, iou, _ = compute_metrics(probs, masks)
                ious.append(iou)
        val_iou = float(np.mean(ious)) if ious else 0.0

        history["train_loss"].append(train_loss)
        history["val_iou"].append(val_iou)
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
              f"val_IoU={val_iou:.4f}")

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "unet_crack.pt"))
    return model, test_ds, history


def final_benchmark(model, test_ds):
    """Report accuracy/IoU/Dice on the full test set + save overlay figures."""
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    accs, ious, dices = [], [], []
    model.eval()

    fig, axes = plt.subplots(min(4, len(test_ds)), 3, figsize=(9, 3 * min(4, len(test_ds))))
    with torch.no_grad():
        for i, (img, mask) in enumerate(test_loader):
            img, mask = img.to(device), mask.to(device)
            probs = torch.sigmoid(model(img))
            acc, iou, dice = compute_metrics(probs, mask)
            accs.append(acc); ious.append(iou); dices.append(dice)

            if i < 4:
                axes[i, 0].imshow(img[0, 0].cpu(), cmap="gray")
                axes[i, 0].set_title("Input")
                axes[i, 1].imshow(mask[0, 0].cpu(), cmap="gray")
                axes[i, 1].set_title("Ground truth")
                axes[i, 2].imshow((probs[0, 0].cpu() > 0.5), cmap="gray")
                axes[i, 2].set_title("Prediction")
                for j in range(3):
                    axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_test_predictions.png"), dpi=150)
    plt.close()

    print("\n=== Final test-set benchmark ===")
    print(f"Pixel accuracy: {np.mean(accs):.4f}")
    print(f"Mean IoU:       {np.mean(ious):.4f}")
    print(f"Mean Dice:      {np.mean(dices):.4f}")
    print("(Saved qualitative overlay figure to outputs/03_test_predictions.png)")


if __name__ == "__main__":
    model, test_ds, history = train()
    final_benchmark(model, test_ds)

    plt.figure(figsize=(6, 4))
    plt.plot(history["train_loss"], label="train loss")
    plt.plot(history["val_iou"], label="val IoU")
    plt.xlabel("Epoch"); plt.legend(); plt.title("Training curves")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_training_curves.png"), dpi=150)
