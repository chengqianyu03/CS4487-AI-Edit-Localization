from __future__ import annotations

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .adn import SRMFilter, conv_block, zscore_spatial
from .base import SegmentationModel


class ConvNeXtForensicPyramid(SegmentationModel):
    """Hierarchical ConvNeXt-V2 (1/4, 1/8, 1/16, 1/32) + Multi-Scale Forensic FPN."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 512,
        variant: str = "base",
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 32 or image_size % 32:
            raise ValueError("ConvNeXtForensicPyramid image_size must be a positive multiple of 32.")
        if variant not in ("base", "tiny"):
            raise ValueError(f"Unsupported ConvNeXt-V2 variant: {variant}")
        self.image_size = image_size
        self.variant = variant
        model_name = (
            "convnextv2_base.fcmae_ft_in22k_in1k_384"
            if variant == "base"
            else "convnextv2_tiny.fcmae_ft_in22k_in1k_384"
        )
        self.encoder = timm.create_model(model_name, pretrained=pretrained, features_only=True)
        if gradient_checkpointing and hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(True)

        c1, c2, c3, c4 = self.encoder.feature_info.channels()  # base: [128, 256, 512, 1024]
        fpn_dim = 192 if variant == "base" else 128

        self.srm = SRMFilter()

        # Lateral 1x1 projections from 1/4, 1/8, 1/16, 1/32 stages
        self.lat4 = nn.Sequential(nn.Conv2d(c4, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat3 = nn.Sequential(nn.Conv2d(c3, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat2 = nn.Sequential(nn.Conv2d(c2, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat1 = nn.Sequential(nn.Conv2d(c1, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())

        # Smooth 3x3 blocks at 1/16, 1/8, 1/4
        self.smooth3 = conv_block(fpn_dim, fpn_dim)
        self.smooth2 = conv_block(fpn_dim, fpn_dim)
        # At 1/4 resolution, inject pooled forensic & SRM cues directly into the high-res feature map
        self.cue4_enc = conv_block(5, 32)
        self.smooth1 = conv_block(fpn_dim + 32, 96)

        # Multi-scale aggregation head from (p4, p3, p2) -> 1/4 -> full resolution
        self.head_up = conv_block(96, 48)

        # Full-resolution crisp boundary refinement with native RGB + SRM + Forensic pyramid
        self.forensic_b1 = nn.Conv2d(3, 8, 3, padding=1, dilation=1)
        self.forensic_b2 = nn.Conv2d(3, 8, 3, padding=2, dilation=2)
        self.forensic_merge = nn.Sequential(
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 8, 3, padding=1),
            nn.GELU(),
        )
        self.fuse = conv_block(48 + 3 + 3 + 8, 32)
        self.out = nn.Conv2d(32, 1, 1)

        self.register_buffer("pixel_mean", torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1))

    @staticmethod
    def _augment_forensic(forensic: Tensor, training: bool) -> Tensor:
        if not training:
            return forensic
        b = forensic.shape[0]
        device = forensic.device
        dtype = forensic.dtype
        # 1) 30% complete forensic dropout so ConvNeXt-V2 learns pure semantic+SRM segmentation
        keep = (torch.rand((b, 1, 1, 1), device=device) >= 0.30).to(dtype)
        forensic = forensic * keep
        # 2) 25% synthetic background floor noise (0.01 - 0.08) to immunize against non-JPEG/Grok scans
        inject = (torch.rand((b, 1, 1, 1), device=device) < 0.25).to(dtype) * keep
        floor = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(0.01, 0.08) * inject
        spatial_jit = torch.empty_like(forensic[:, 0:1]).uniform_(0.6, 1.4)
        noisy_inv = (forensic[:, 0:1] + floor * spatial_jit).clamp(0.0, 1.0)
        unc = forensic[:, 2:3]
        noisy_rate = torch.where(unc > 0.05, (noisy_inv / unc.clamp_min(0.05)).clamp(0.0, 1.0), torch.zeros_like(unc))
        return torch.cat((noisy_inv, noisy_rate, unc), dim=1)

    def forward(self, images: Tensor, forensic: Tensor | None = None) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images shaped [B, 3, {self.image_size}, {self.image_size}].")
        if forensic is None:
            forensic = images.new_zeros((images.shape[0], 3, self.image_size, self.image_size))
        else:
            forensic = self._augment_forensic(forensic, self.training)

        x_norm = (images - self.pixel_mean) / self.pixel_std
        f1, f2, f3, f4 = self.encoder(x_norm)  # 1/4, 1/8, 1/16, 1/32

        p4 = self.lat4(f4)
        p3 = self.smooth3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1_base = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False)

        noise_hi = self.srm(images)
        noise_energy = noise_hi.abs().mean(dim=1, keepdim=True)
        q_hw = f1.shape[-2:]
        srm_p = F.adaptive_avg_pool2d(noise_energy, q_hw)
        srm_sq = F.adaptive_avg_pool2d(noise_energy.square(), q_hw)
        srm_std = (srm_sq - srm_p.square()).clamp_min(0.0).sqrt()
        inv_p = F.adaptive_avg_pool2d(forensic[:, 1:2], q_hw)
        unc_p = F.adaptive_avg_pool2d(forensic[:, 2:3], q_hw)

        # Relative z-scored inv_rate makes the 1/4 decoder invariant to uniform background floor offsets
        cue4 = torch.cat(
            (
                zscore_spatial(srm_p),
                zscore_spatial(srm_std),
                zscore_spatial(inv_p),
                inv_p * 2.0 - 1.0,
                unc_p * 2.0 - 1.0,
            ),
            dim=1,
        )
        p1 = self.smooth1(torch.cat((p1_base, self.cue4_enc(cue4)), dim=1))

        up = F.interpolate(p1, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        up = self.head_up(up)
        f_hi = self.forensic_merge(torch.cat((self.forensic_b1(forensic), self.forensic_b2(forensic)), dim=1))
        fused = self.fuse(torch.cat((up, images, noise_hi, f_hi), dim=1))
        return self.out(fused)
