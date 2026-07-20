"""
Stage 2 — CNN architecture for crack segmentation.

A compact U-Net: encoder (downsampling, feature extraction) + decoder
(upsampling with skip connections) that outputs a per-pixel crack probability
map. This is the standard architecture for binary image segmentation and is
light enough to train on a modest borehole-image dataset.
"""
import torch
import torch.nn as nn


def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Small U-Net for binary (crack vs. background) segmentation.

    in_channels=1 for grayscale borehole images; out_channels=1 (sigmoid over
    logits gives the crack probability per pixel).
    """

    def __init__(self, in_channels=1, out_channels=1, base=32):
        super().__init__()
        self.enc1 = double_conv(in_channels, base)
        self.enc2 = double_conv(base, base * 2)
        self.enc3 = double_conv(base * 2, base * 4)
        self.enc4 = double_conv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = double_conv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = double_conv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = double_conv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = double_conv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = double_conv(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)  # raw logits; apply sigmoid outside for probs


class DiceBCELoss(nn.Module):
    """Combines BCE + Dice loss — handles the heavy class imbalance (cracks
    are a small minority of pixels) better than BCE alone."""

    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        smooth = 1e-6
        intersection = (probs * targets).sum()
        dice = (2 * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
        dice_loss = 1 - dice
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss


if __name__ == "__main__":
    model = UNet()
    x = torch.randn(2, 1, 256, 256)
    y = model(x)
    print("Output shape:", y.shape)  # expect (2, 1, 256, 256)
