#!/usr/bin/env python3
"""
Training script for the de-raining model.

Usage:
    python train_derainer.py --data /path/to/dataset --epochs 100

Dataset structure:
    dataset/
        train/
            rain/       # Rainy images
            clean/      # Corresponding clean images (same filenames)
        val/
            rain/
            clean/
"""

import argparse
import os
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image
import numpy as np

from derainer_model import get_model


class DeRainDataset(Dataset):
    """Dataset for paired rainy/clean images."""

    def __init__(self, data_dir: str, split: str = "train", img_size: int = 256):
        self.rain_dir = Path(data_dir) / split / "rain"
        self.clean_dir = Path(data_dir) / split / "clean"
        self.img_size = img_size
        self.split = split

        # Get all rain images
        self.images = sorted([
            f.name for f in self.rain_dir.iterdir()
            if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
        ])

        if len(self.images) == 0:
            raise ValueError(f"No images found in {self.rain_dir}")

        print(f"Found {len(self.images)} image pairs in {split} set")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        # Load images
        rain_path = self.rain_dir / img_name
        clean_path = self.clean_dir / img_name

        rain_img = Image.open(rain_path).convert('RGB')
        clean_img = Image.open(clean_path).convert('RGB')

        # Apply transforms
        if self.split == "train":
            rain_img, clean_img = self._augment(rain_img, clean_img)
        else:
            rain_img, clean_img = self._resize(rain_img, clean_img)

        # Convert to tensor and normalize to [0, 1]
        rain_tensor = TF.to_tensor(rain_img)
        clean_tensor = TF.to_tensor(clean_img)

        return rain_tensor, clean_tensor

    def _augment(self, rain_img, clean_img):
        """Apply synchronized augmentations to both images."""
        # Random crop
        i, j, h, w = transforms.RandomCrop.get_params(
            rain_img, output_size=(self.img_size, self.img_size)
        )
        rain_img = TF.crop(rain_img, i, j, h, w)
        clean_img = TF.crop(clean_img, i, j, h, w)

        # Random horizontal flip
        if np.random.random() > 0.5:
            rain_img = TF.hflip(rain_img)
            clean_img = TF.hflip(clean_img)

        # Random vertical flip
        if np.random.random() > 0.5:
            rain_img = TF.vflip(rain_img)
            clean_img = TF.vflip(clean_img)

        # Random 90-degree rotation
        if np.random.random() > 0.5:
            angle = np.random.choice([90, 180, 270])
            rain_img = TF.rotate(rain_img, angle)
            clean_img = TF.rotate(clean_img, angle)

        return rain_img, clean_img

    def _resize(self, rain_img, clean_img):
        """Resize images for validation."""
        rain_img = TF.resize(rain_img, [self.img_size, self.img_size])
        clean_img = TF.resize(clean_img, [self.img_size, self.img_size])
        return rain_img, clean_img


class CombinedLoss(nn.Module):
    """Combined L1 + SSIM loss for better perceptual quality."""

    def __init__(self, l1_weight: float = 1.0, ssim_weight: float = 0.1):
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.l1_loss = nn.L1Loss()

    def forward(self, pred, target):
        l1 = self.l1_loss(pred, target)
        ssim = 1 - self._ssim(pred, target)
        return self.l1_weight * l1 + self.ssim_weight * ssim

    def _ssim(self, x, y, window_size=11):
        """Simplified SSIM computation."""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        mu_x = nn.functional.avg_pool2d(x, window_size, stride=1, padding=window_size // 2)
        mu_y = nn.functional.avg_pool2d(y, window_size, stride=1, padding=window_size // 2)

        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x_sq = nn.functional.avg_pool2d(x ** 2, window_size, stride=1, padding=window_size // 2) - mu_x_sq
        sigma_y_sq = nn.functional.avg_pool2d(y ** 2, window_size, stride=1, padding=window_size // 2) - mu_y_sq
        sigma_xy = nn.functional.avg_pool2d(x * y, window_size, stride=1, padding=window_size // 2) - mu_xy

        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
                   ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))

        return ssim_map.mean()


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Calculate Peak Signal-to-Noise Ratio."""
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(1.0 / mse).item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_psnr = 0

    for batch_idx, (rain, clean) in enumerate(dataloader):
        rain, clean = rain.to(device), clean.to(device)

        optimizer.zero_grad()
        output = model(rain)
        loss = criterion(output, clean)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_psnr += psnr(output.detach(), clean)

        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{len(dataloader)}, Loss: {loss.item():.4f}")

    return total_loss / len(dataloader), total_psnr / len(dataloader)


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    total_psnr = 0

    for rain, clean in dataloader:
        rain, clean = rain.to(device), clean.to(device)
        output = model(rain)

        total_loss += criterion(output, clean).item()
        total_psnr += psnr(output, clean)

    return total_loss / len(dataloader), total_psnr / len(dataloader)


def train(
    data_dir: str,
    output_dir: str = "derainer_output",
    model_type: str = "unet",
    epochs: int = 100,
    batch_size: int = 8,
    img_size: int = 256,
    lr: float = 1e-4,
    device: str = "cuda"
):
    """
    Train the de-raining model.

    Args:
        data_dir: Path to dataset directory
        output_dir: Directory to save checkpoints
        model_type: "unet" or "resnet"
        epochs: Number of training epochs
        batch_size: Training batch size
        img_size: Image size for training
        lr: Learning rate
        device: Training device
    """
    # Setup
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Create datasets
    train_dataset = DeRainDataset(data_dir, split="train", img_size=img_size)
    val_dataset = DeRainDataset(data_dir, split="val", img_size=img_size)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True
    )

    # Create model
    model = get_model(model_type).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = CombinedLoss(l1_weight=1.0, ssim_weight=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    best_psnr = 0
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        print("-" * 40)

        train_loss, train_psnr = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_psnr = validate(model, val_loader, criterion, device)

        scheduler.step()

        print(f"Train Loss: {train_loss:.4f}, Train PSNR: {train_psnr:.2f} dB")
        print(f"Val Loss: {val_loss:.4f}, Val PSNR: {val_psnr:.2f} dB")

        # Save best model
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'psnr': val_psnr,
            }, output_path / "best_derainer.pth")
            print(f"Saved new best model with PSNR: {val_psnr:.2f} dB")

        # Save latest
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'psnr': val_psnr,
        }, output_path / "latest_derainer.pth")

    print(f"\nTraining complete! Best PSNR: {best_psnr:.2f} dB")
    print(f"Model saved to: {output_path / 'best_derainer.pth'}")


# ==============================================================================
# DATASET INFORMATION
# ==============================================================================

DATASET_INFO = """
=============================================================================
DE-RAINING DATASETS
=============================================================================

1. Rain100L / Rain100H (Recommended for starting)
   - 200 training / 100 test pairs (Light) or 1800/100 (Heavy)
   - Download: https://www.icst.pku.edu.cn/struct/Projects/joint_rain_removal.html
   - Paper: "Deep Joint Rain Detection and Removal from a Single Image"

2. Rain800
   - 700 training / 100 test pairs
   - Synthetic rain on natural images
   - Download: https://github.com/hezhangsprinter/ID-CGAN

3. Rain1200 / Rain1400
   - Larger synthetic datasets
   - Good for robust training
   - Download: https://github.com/jinnovation/raindrop-removal

4. RainDrop Dataset (For water droplets on lens - your use case!)
   - 1119 pairs of images with/without water droplets
   - Specifically for lens droplet removal
   - Download: https://github.com/rui1996/DeRaindrop
   - Paper: "Attentive Generative Adversarial Network for Raindrop Removal"

5. SPA-Data (Real rain)
   - Real-world rainy/clean pairs
   - More challenging than synthetic
   - Download: https://stevewongv.github.io/derain-project.html

=============================================================================
PREPARING YOUR DATA
=============================================================================

Organize your dataset like this:

    dataset/
        train/
            rain/
                image001.jpg
                image002.jpg
            clean/
                image001.jpg  # Same filename as rain image
                image002.jpg
        val/
            rain/
                image101.jpg
            clean/
                image101.jpg

The rain/ and clean/ images must have matching filenames!

=============================================================================
QUICK START
=============================================================================

# 1. Download a dataset (e.g., RainDrop for lens droplets)
git clone https://github.com/rui1996/DeRaindrop
# Follow their instructions to get the dataset

# 2. Organize into train/val splits with rain/clean folders

# 3. Train
python train_derainer.py --data /path/to/dataset --epochs 100

# 4. Use the trained model
python derainer.py --input rainy_image.jpg --model derainer_output/best_derainer.pth

=============================================================================
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train de-raining model")

    parser.add_argument("--data", help="Path to dataset directory")
    parser.add_argument("--output", default="derainer_output", help="Output directory")
    parser.add_argument("--model", default="unet", choices=["unet", "resnet"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--info", action="store_true", help="Show dataset info")

    args = parser.parse_args()

    if args.info or not args.data:
        print(DATASET_INFO)
    else:
        train(
            data_dir=args.data,
            output_dir=args.output,
            model_type=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.img_size,
            lr=args.lr,
            device=args.device
        )
