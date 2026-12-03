#!/usr/bin/env python3
"""
De-raining Model Architecture

A U-Net based model for removing rain/water droplets from images.
Uses skip connections to preserve fine details while learning to remove artifacts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution block with BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    """Downsampling block: MaxPool + ConvBlock."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBlock(in_channels, out_channels)
        )

    def forward(self, x):
        return self.pool_conv(x)


class UpBlock(nn.Module):
    """Upsampling block with skip connection."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = ConvBlock(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        Args:
            x1: Feature map from decoder (to be upsampled)
            x2: Feature map from encoder (skip connection)
        """
        x1 = self.up(x1)

        # Handle size mismatch due to pooling
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                       diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class DeRainUNet(nn.Module):
    """
    U-Net for image de-raining.

    Takes a rainy image and outputs the clean image.
    Uses residual learning: predicts the rain residual and subtracts from input.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_features: int = 64):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder
        self.inc = ConvBlock(in_channels, base_features)
        self.down1 = DownBlock(base_features, base_features * 2)
        self.down2 = DownBlock(base_features * 2, base_features * 4)
        self.down3 = DownBlock(base_features * 4, base_features * 8)
        self.down4 = DownBlock(base_features * 8, base_features * 16)

        # Decoder
        self.up1 = UpBlock(base_features * 16 + base_features * 8, base_features * 8)
        self.up2 = UpBlock(base_features * 8 + base_features * 4, base_features * 4)
        self.up3 = UpBlock(base_features * 4 + base_features * 2, base_features * 2)
        self.up4 = UpBlock(base_features * 2 + base_features, base_features)

        # Output layer - predicts the rain residual
        self.outc = nn.Conv2d(base_features, out_channels, kernel_size=1)

    def forward(self, x):
        # Save input for residual learning
        input_img = x

        # Encoder path
        x1 = self.inc(x)      # 64
        x2 = self.down1(x1)   # 128
        x3 = self.down2(x2)   # 256
        x4 = self.down3(x3)   # 512
        x5 = self.down4(x4)   # 1024

        # Decoder path with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Output: residual (rain layer)
        rain = self.outc(x)

        # Residual learning: clean = input - rain
        # Clamp to valid image range
        clean = torch.clamp(input_img - rain, 0, 1)

        return clean


class DeRainResNet(nn.Module):
    """
    Lighter ResNet-based de-raining model.

    Good for faster inference when you don't need maximum quality.
    """

    def __init__(self, in_channels: int = 3, num_features: int = 64, num_blocks: int = 8):
        super().__init__()

        # Initial feature extraction
        self.conv_in = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        # Residual blocks
        self.res_blocks = nn.Sequential(*[
            ResidualBlock(num_features) for _ in range(num_blocks)
        ])

        # Output reconstruction
        self.conv_out = nn.Conv2d(num_features, in_channels, kernel_size=3, padding=1)

    def forward(self, x):
        features = self.conv_in(x)
        features = self.res_blocks(features)
        residual = self.conv_out(features)

        # Residual learning
        clean = torch.clamp(x - residual, 0, 1)
        return clean


class ResidualBlock(nn.Module):
    """Basic residual block."""

    def __init__(self, num_features: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features, num_features, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features),
        )

    def forward(self, x):
        return x + self.conv(x)


def get_model(model_type: str = "unet", **kwargs) -> nn.Module:
    """
    Get a de-raining model.

    Args:
        model_type: "unet" for best quality, "resnet" for faster inference
        **kwargs: Model-specific arguments

    Returns:
        De-raining model
    """
    if model_type == "unet":
        return DeRainUNet(**kwargs)
    elif model_type == "resnet":
        return DeRainResNet(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test model
    model = DeRainUNet()
    x = torch.randn(1, 3, 256, 256)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
