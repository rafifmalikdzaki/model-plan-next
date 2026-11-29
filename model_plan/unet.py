"""The compact segmentation U-Net supported by the CPU capture adapter."""

import torch
from torch import nn


class UNet(nn.Module):
    """Two downsampling levels with ordered decoder and skip concatenation."""

    def __init__(self) -> None:
        super().__init__()
        self._add_stage("enc1", 1, 4)
        self.pool1 = nn.MaxPool2d(2)
        self._add_stage("enc2", 4, 8)
        self.pool2 = nn.MaxPool2d(2)
        self._add_stage("bottleneck", 8, 16)
        self.up2 = nn.ConvTranspose2d(16, 8, 2, stride=2, device="cpu", dtype=torch.float32)
        self._add_stage("dec2", 16, 8)
        self.up1 = nn.ConvTranspose2d(8, 4, 2, stride=2, device="cpu", dtype=torch.float32)
        self._add_stage("dec1", 8, 4)
        self.classifier = nn.Conv2d(4, 2, 1, device="cpu", dtype=torch.float32)

    def _add_stage(self, name: str, in_channels: int, out_channels: int) -> None:
        for index, channels in enumerate((in_channels, out_channels), start=1):
            self.add_module(
                f"{name}_conv{index}",
                nn.Conv2d(channels, out_channels, 3, padding=1, device="cpu", dtype=torch.float32),
            )
            self.add_module(f"{name}_relu{index}", nn.ReLU())

    def _stage(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        for index in (1, 2):
            tensor = getattr(self, f"{name}_conv{index}")(tensor)
            tensor = getattr(self, f"{name}_relu{index}")(tensor)
        return tensor

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skip1 = self._stage("enc1", image)
        skip2 = self._stage("enc2", self.pool1(skip1))
        center = self._stage("bottleneck", self.pool2(skip2))
        concat2 = torch.cat((self.up2(center), skip2), dim=1)
        decoder2 = self._stage("dec2", concat2)
        concat1 = torch.cat((self.up1(decoder2), skip1), dim=1)
        decoder1 = self._stage("dec1", concat1)
        return self.classifier(decoder1)


def build_unet() -> UNet:
    """Construct the capture-compatible U-Net with CPU float32 parameters."""
    return UNet()
