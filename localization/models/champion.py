"""Champion Stage-1 (DINOv2-Reg & ConvNeXt-V2) and Stage-2 (RobustParentResidualExpert) architectures."""
from __future__ import annotations

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..forensics import FORENSIC_CHANNELS
from .adn import LoRALinear, SHC, SRMFilter, conv_block, load_dinov2, local_inconsistency, zscore_spatial
from .base import SegmentationModel


class BayarConv2d(nn.Module):
    """Learnable constrained manipulation-trace filter (center = -1, neighbor sum = +1) for JPEG & WebP."""

    def __init__(self, in_ch: int = 3, out_ch: int = 6) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel = nn.Parameter(torch.randn(out_ch, in_ch, 5, 5) * 0.05)

    def _constrained_weight(self) -> Tensor:
        w = self.kernel.clone()
        w[:, :, 2, 2] = 0.0
        denom = w.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        # Soft L1/sum normalization to keep gradients well-conditioned under bf16
        w_pos = F.softmax(w.flatten(-2), dim=-1).view_as(w)
        w_pos = w_pos.clone()
        center_val = w_pos[:, :, 2, 2].unsqueeze(-1).unsqueeze(-1)
        w_pos[:, :, 2, 2] = 0.0
        w_pos = w_pos / (1.0 - center_val).clamp_min(1e-6)
        w_pos[:, :, 2, 2] = -1.0
        return w_pos / float(self.in_ch)

    def forward(self, x: Tensor) -> Tensor:
        w = self._constrained_weight().to(dtype=x.dtype)
        return F.conv2d(x, w, padding=2).clamp(-2.0, 2.0)


class DilatedForensicPyramid(nn.Module):
    """Multi-scale dilated stem over 6-channel calibrated native forensics."""

    def __init__(self, in_ch: int = FORENSIC_CHANNELS, out_ch: int = 16) -> None:
        super().__init__()
        self.b1 = nn.Conv2d(in_ch, 12, 3, padding=1, dilation=1)
        self.b2 = nn.Conv2d(in_ch, 12, 3, padding=3, dilation=3)
        self.b3 = nn.Conv2d(in_ch, 12, 3, padding=6, dilation=6)
        self.merge = nn.Sequential(
            nn.GroupNorm(6, 36),
            nn.GELU(),
            nn.Conv2d(36, out_ch, 3, padding=1),
            nn.GroupNorm(4, out_ch),
            nn.GELU(),
        )

    def forward(self, f: Tensor) -> Tensor:
        return self.merge(torch.cat((self.b1(f), self.b2(f), self.b3(f)), dim=1))


class ChampionDinoReg(SegmentationModel):
    """Register-DINOv2 (ViT-L/14-reg4 or ViT-B/14-reg4) + Full Attn/MLP LoRA + 6-ch Calibrated Forensics."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 518,
        backbone: str = "dinov2_vitl14_reg",
        rank: int = 16,
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 14 or image_size % 14:
            raise ValueError("ChampionDinoReg image_size must be a multiple of 14.")
        self.image_size = image_size
        self.backbone = backbone
        self.rank = rank
        self.gradient_checkpointing = gradient_checkpointing

        self.vit = load_dinov2(backbone, pretrained=pretrained)
        self.vit.requires_grad_(False)
        depth = len(self.vit.blocks)
        self.taps = (5, 11, 17, 23) if depth == 24 else (2, 5, 8, 11)
        alpha = float(rank * 2)
        for blk in self.vit.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank, alpha=alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank, alpha=alpha)
            if hasattr(blk, "mlp") and hasattr(blk.mlp, "fc1") and isinstance(blk.mlp.fc1, nn.Linear):
                blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, rank=rank, alpha=alpha)
            if hasattr(blk, "mlp") and hasattr(blk.mlp, "fc2") and isinstance(blk.mlp.fc2, nn.Linear):
                blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, rank=rank, alpha=alpha)
        if getattr(self.vit, "register_tokens", None) is not None:
            self.vit.register_tokens.requires_grad_(True)

        dim = self.vit.embed_dim
        self.num_reg = int(getattr(self.vit, "num_register_tokens", 0))
        self.tap_projs = nn.ModuleList(
            nn.Sequential(nn.Conv2d(dim, 192, 1), nn.GroupNorm(8, 192), nn.GELU()) for _ in self.taps
        )
        self.reduce = nn.Sequential(nn.Conv2d(192 * len(self.taps), 256, 3, padding=1), nn.GroupNorm(8, 256), nn.GELU())
        self.shc = SHC(dim, num_prototypes=16)
        self.srm = SRMFilter()
        self.bayar = BayarConv2d(3, 6)

        # 9-ch patch cue: [SHC, spatial_inconsistency, srm_mean, srm_std, native_hf_z, inv_rate, boosted, obs, has_gamut]
        cue_ch = 9
        hid = 48
        self.cue_enc = conv_block(cue_ch, hid)
        self.film0 = nn.Conv2d(hid, 2 * 192, 1)
        self.film1 = nn.Conv2d(hid, 2 * 128, 1)
        nn.init.zeros_(self.film0.weight)
        nn.init.zeros_(self.film0.bias)
        nn.init.zeros_(self.film1.weight)
        nn.init.zeros_(self.film1.bias)

        self.proj = nn.Sequential(nn.Conv2d(256, 192, 1), nn.GroupNorm(8, 192), nn.GELU())
        self.b1 = conv_block(192, 128)
        self.b2 = conv_block(128, 80)
        self.b3 = conv_block(80, 48)

        self.forensic_pyr = DilatedForensicPyramid(FORENSIC_CHANNELS, 16)
        self.fuse = conv_block(48 + 3 + 3 + 6 + 16, 48)
        self.out = nn.Conv2d(48, 1, 1)

        self.register_buffer("pixel_mean", torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1))

    @staticmethod
    def _film(x: Tensor, params: Tensor) -> Tensor:
        a, b = params.chunk(2, dim=1)
        return x * (1.0 + torch.tanh(a)) + b

    def _forward_vit_taps(self, x: Tensor) -> tuple[list[Tensor], Tensor]:
        b, _, h, w = x.shape
        gh, gw = h // 14, w // 14
        tokens = self.vit.prepare_tokens_with_masks(x, None)
        tap_set = set(self.taps)
        skip = 1 + self.num_reg
        collected: list[Tensor] = []
        for idx, blk in enumerate(self.vit.blocks):
            if self.training and self.gradient_checkpointing:
                tokens = checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
            if idx in tap_set:
                normed = self.vit.norm(tokens)[:, skip:]
                feat = normed.reshape(b, gh, gw, -1).permute(0, 3, 1, 2).contiguous()
                collected.append(feat)
        last_norm = F.normalize(collected[-1], dim=1)
        return collected, last_norm

    def forward(self, images: Tensor, forensic: Tensor | None = None) -> Tensor:
        b, _, h, w = images.shape
        if forensic is None:
            forensic = images.new_zeros((b, FORENSIC_CHANNELS, h, w))

        x_norm = (images - self.pixel_mean) / self.pixel_std
        taps, last_feat = self._forward_vit_taps(x_norm)
        gh, gw = last_feat.shape[-2:]

        multi = torch.cat([proj(t) for proj, t in zip(self.tap_projs, taps)], dim=1)
        feat = self.reduce(multi)

        noise_srm = self.srm(images)
        noise_bayar = self.bayar(images)
        noise_energy = noise_srm.abs().mean(dim=1, keepdim=True)
        noise_pool = F.adaptive_avg_pool2d(noise_energy, (gh, gw))
        noise_sq = F.adaptive_avg_pool2d(noise_energy.square(), (gh, gw))
        noise_std = (noise_sq - noise_pool.square()).clamp_min(0.0).sqrt()

        f_pool = F.adaptive_avg_pool2d(forensic, (gh, gw))
        hesitation = self.shc(last_feat.detach())
        inconsistency = local_inconsistency(last_feat.detach())
        cue = torch.cat(
            (
                zscore_spatial(hesitation),
                zscore_spatial(inconsistency),
                zscore_spatial(noise_pool),
                zscore_spatial(noise_std),
                zscore_spatial(f_pool[:, 4:5]),
                f_pool[:, 2:3] * 2.0 - 1.0,
                f_pool[:, 3:4] * 2.0 - 1.0,
                f_pool[:, 1:2] * 2.0 - 1.0,
                f_pool[:, 5:6] * 2.0 - 1.0,
            ),
            dim=1,
        )
        e = self.cue_enc(cue)

        x = self.proj(feat)
        x = self._film(x, self.film0(e))
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        x = self.b1(x)
        e4 = F.interpolate(e, scale_factor=4, mode="bilinear", align_corners=False)
        x = self._film(x, self.film1(e4))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.b2(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        x = self.b3(x)

        f_hi = self.forensic_pyr(forensic)
        fused = self.fuse(torch.cat((x, images, noise_srm, noise_bayar, f_hi), dim=1))
        return self.out(fused)


class ChampionConvNeXtV2(SegmentationModel):
    """ConvNeXt-V2-Base (1/4, 1/8, 1/16, 1/32 FPN) + Bayar/SRM + 6-ch Calibrated Forensics."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 640,
        variant: str = "base",
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 32 or image_size % 32:
            raise ValueError("ChampionConvNeXtV2 image_size must be a multiple of 32.")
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

        c1, c2, c3, c4 = self.encoder.feature_info.channels()
        fpn_dim = 192 if variant == "base" else 128

        self.srm = SRMFilter()
        self.bayar = BayarConv2d(3, 6)

        self.lat4 = nn.Sequential(nn.Conv2d(c4, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat3 = nn.Sequential(nn.Conv2d(c3, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat2 = nn.Sequential(nn.Conv2d(c2, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat1 = nn.Sequential(nn.Conv2d(c1, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())

        self.smooth3 = conv_block(fpn_dim, fpn_dim)
        self.smooth2 = conv_block(fpn_dim, fpn_dim)
        # 8-ch 1/4-resolution forensic cue: [z(srm), z(srm_std), z(hf), rate, boost, obs, has_gamut, z(bayar)]
        self.cue4_enc = conv_block(8, 48)
        self.smooth1 = conv_block(fpn_dim * 2 + 48, 128)
        self.head_up = conv_block(128, 48)

        self.forensic_pyr = DilatedForensicPyramid(FORENSIC_CHANNELS, 16)
        self.fuse = conv_block(48 + 3 + 3 + 6 + 16, 48)
        self.out = nn.Conv2d(48, 1, 1)

        self.register_buffer("pixel_mean", torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1))

    def forward(self, images: Tensor, forensic: Tensor | None = None) -> Tensor:
        b, _, h, w = images.shape
        if forensic is None:
            forensic = images.new_zeros((b, FORENSIC_CHANNELS, h, w))

        x_norm = (images - self.pixel_mean) / self.pixel_std
        f1, f2, f3, f4 = self.encoder(x_norm)
        q_hw = f1.shape[-2:]

        p4 = self.lat4(f4)
        p3 = self.smooth3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1_base = self.lat1(f1) + F.interpolate(p2, size=q_hw, mode="bilinear", align_corners=False)
        # Multi-scale pyramid context concatenated at 1/4 scale
        ms_ctx = (
            F.interpolate(p4, size=q_hw, mode="bilinear", align_corners=False)
            + F.interpolate(p3, size=q_hw, mode="bilinear", align_corners=False)
            + F.interpolate(p2, size=q_hw, mode="bilinear", align_corners=False)
        ) / 3.0

        noise_srm = self.srm(images)
        noise_bayar = self.bayar(images)
        srm_e = noise_srm.abs().mean(dim=1, keepdim=True)
        bayar_e = noise_bayar.abs().mean(dim=1, keepdim=True)
        srm_p = F.adaptive_avg_pool2d(srm_e, q_hw)
        srm_sq = F.adaptive_avg_pool2d(srm_e.square(), q_hw)
        srm_std = (srm_sq - srm_p.square()).clamp_min(0.0).sqrt()
        bayar_p = F.adaptive_avg_pool2d(bayar_e, q_hw)
        f_p = F.adaptive_avg_pool2d(forensic, q_hw)

        cue4 = torch.cat(
            (
                zscore_spatial(srm_p),
                zscore_spatial(srm_std),
                zscore_spatial(f_p[:, 4:5]),
                f_p[:, 2:3] * 2.0 - 1.0,
                f_p[:, 3:4] * 2.0 - 1.0,
                f_p[:, 1:2] * 2.0 - 1.0,
                f_p[:, 5:6] * 2.0 - 1.0,
                zscore_spatial(bayar_p),
            ),
            dim=1,
        )
        p1 = self.smooth1(torch.cat((p1_base, ms_ctx, self.cue4_enc(cue4)), dim=1))
        up = F.interpolate(p1, size=(h, w), mode="bilinear", align_corners=False)
        up = self.head_up(up)

        f_hi = self.forensic_pyr(forensic)
        fused = self.fuse(torch.cat((up, images, noise_srm, noise_bayar, f_hi), dim=1))
        return self.out(fused)


class SEBlock(nn.Module):
    def __init__(self, width: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, width // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(width, mid, 1),
            nn.SiLU(),
            nn.Conv2d(mid, width, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.fc(x)


class ResBlockSE(nn.Module):
    def __init__(self, width: int, dilation: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            SEBlock(width),
        )
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + 0.5 * self.net(x))


NATIVE_EXPERT_CHANNELS = 18


class RobustParentResidualExpert(SegmentationModel):
    """Regime-aware parent-conditioned native U-Net refiner (lossless WebP + Grok JPEG + Whole JPEG)."""

    def __init__(self, widths: tuple[int, ...] = (48, 80, 112, 160)) -> None:
        super().__init__()
        self.widths = widths
        self.stem = nn.Sequential(
            nn.Conv2d(NATIVE_EXPERT_CHANNELS, widths[0], 3, padding=1),
            nn.GroupNorm(8, widths[0]),
            nn.SiLU(),
            ResBlockSE(widths[0]),
        )
        self.down = nn.ModuleList(
            nn.Sequential(
                nn.AvgPool2d(2),
                nn.Conv2d(low, high, 1),
                nn.GroupNorm(8, high),
                nn.SiLU(),
                ResBlockSE(high),
            )
            for low, high in zip(widths[:-1], widths[1:])
        )
        # Multi-dilation bottleneck for wide boundary & interior context
        self.mid = nn.Sequential(
            ResBlockSE(widths[-1], dilation=1),
            ResBlockSE(widths[-1], dilation=2),
            ResBlockSE(widths[-1], dilation=4),
        )
        self.up = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(high + low, low, 1),
                nn.GroupNorm(8, low),
                nn.SiLU(),
                ResBlockSE(low),
            )
            for low, high in reversed(list(zip(widths[:-1], widths[1:])))
        )
        self.boundary = nn.Conv2d(widths[0], 1, 1)
        # Correction head takes decoder hidden + boundary prob + parent logit + has_gamut flag
        self.correction = nn.Sequential(
            nn.Conv2d(widths[0] + 3, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 1, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 4 or values.shape[1] != NATIVE_EXPERT_CHANNELS:
            raise ValueError(f"Expected {NATIVE_EXPERT_CHANNELS} native expert channels, got {values.shape}")
        parent_norm = values[:, 15:16]
        has_gamut = values[:, 14:15]
        skips = [self.stem(values)]
        for stage in self.down:
            skips.append(stage(skips[-1]))
        hidden = self.mid(skips.pop())
        for stage, skip in zip(self.up, reversed(skips)):
            hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = stage(torch.cat((skip, hidden), dim=1))
        boundary = self.boundary(hidden)
        delta = self.correction(torch.cat((hidden, boundary.sigmoid(), parent_norm, has_gamut), dim=1))
        return torch.cat((delta, boundary), dim=1)
