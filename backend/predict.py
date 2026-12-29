
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = ConvBlock(3, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)

        self.bottleneck = ConvBlock(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = ConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = ConvBlock(64, 32)

        self.output = nn.Conv2d(32, 5, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))

        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.output(d1)


def generate_damage_heatmap(prediction):
    """
    Generate a colour heatmap from predicted damage classes.

    Class 0: Background
    Class 1: No Damage
    Class 2: Minor Damage
    Class 3: Major Damage
    Class 4: Destroyed

    Returns a BGR image suitable for OpenCV.
    """

    damage_map = np.asarray(prediction).astype(np.uint8)

    heatmap = np.zeros(
        (damage_map.shape[0], damage_map.shape[1], 3),
        dtype=np.uint8
    )

    heatmap[damage_map == 1] = [0, 255, 0]
    heatmap[damage_map == 2] = [0, 255, 255]
    heatmap[damage_map == 3] = [0, 165, 255]
    heatmap[damage_map == 4] = [0, 0, 255]

    return heatmap


def create_heatmap_overlay(original_image, prediction, alpha=0.45):
    """
    Overlay predicted damage regions on the original image.
    """

    original = np.asarray(original_image).astype(np.uint8)

    heatmap = generate_damage_heatmap(prediction)

    if original.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(
            heatmap,
            (original.shape[1], original.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    original_bgr = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)

    overlay = cv2.addWeighted(
        original_bgr,
        1 - alpha,
        heatmap,
        alpha,
        0
    )

    return overlay
