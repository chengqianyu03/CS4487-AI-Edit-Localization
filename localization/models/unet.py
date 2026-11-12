from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, ResNet34_Weights, resnet18, resnet34

from .base import SegmentationModel


class DecoderBlock(nn.Module):
    def __init__(self, inputs: int, skip_channels: int, outputs: int) -> None:
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(inputs + skip_channels, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convolutions(torch.cat((x, skip), dim=1))


class ResNetUNet(SegmentationModel):
    def __init__(
        self, encoder_name: str, image_size: int, pretrained: bool, weights_dir: Path,
    ) -> None:
        super().__init__()
        if image_size < 32 or image_size % 32:
            raise ValueError("U-Net image size must be a positive multiple of 32.")
        if encoder_name == "resnet18":
            encoder, weights = resnet18(weights=None), ResNet18_Weights.DEFAULT
        elif encoder_name == "resnet34":
            encoder, weights = resnet34(weights=None), ResNet34_Weights.DEFAULT
        else:
            raise ValueError(f"Unsupported U-Net encoder: {encoder_name}")
        if pretrained:
            encoder.load_state_dict(
                weights.get_state_dict(progress=True, check_hash=True, model_dir=str(weights_dir))
            )
        encoder.fc = nn.Identity()
        self.encoder = encoder
        self.image_size = image_size
        self.decode4 = DecoderBlock(512, 256, 256)
        self.decode3 = DecoderBlock(256, 128, 128)
        self.decode2 = DecoderBlock(128, 64, 64)
        self.decode1 = DecoderBlock(64, 64, 32)
        self.head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        self.register_buffer("pixel_mean", torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1))

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images shaped [B, 3, {self.image_size}, {self.image_size}].")
        x = (images - self.pixel_mean) / self.pixel_std
        e0 = self.encoder.relu(self.encoder.bn1(self.encoder.conv1(x)))
        e1 = self.encoder.layer1(self.encoder.maxpool(e0))
        e2 = self.encoder.layer2(e1)
        e3 = self.encoder.layer3(e2)
        e4 = self.encoder.layer4(e3)
        x = self.decode4(e4, e3)
        x = self.decode3(x, e2)
        x = self.decode2(x, e1)
        x = self.decode1(x, e0)
        x = F.interpolate(x, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(x)
