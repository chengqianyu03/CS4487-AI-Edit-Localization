"""Champion v3 Stage-1 (DINOv2-ViT-L-Reg4 & ConvNeXt-V2-Large) and Stage-2 (WideRobustResidualExpert)."""
from __future__ import annotations

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..forensics_v3 import FORENSIC_V3_CHANNELS
from .adn import LoRALinear, SHC, SRMFilter, conv_block, load_dinov2, local_inconsistency, zscore_spatial
from .base import SegmentationModel
from .champion import BayarConv2d, ResBlockSE


class DilatedForensicPyramidV3(nn.Module):
    """Multi-scale dilated stem (dilations 1, 3, 6, 12) over 8-ch Bayesian LLR forensics."""

    def __init__(self, in_ch: int = FORENSIC_V3_CHANNELS, out_ch: int = 24) -> None:
        super().__init__()
        self.b1 = nn.Conv2d(in_ch, 12, 3, padding=1, dilation=1)
        self.b2 = nn.Conv2d(in_ch, 12, 3, padding=3, dilation=3)
        self.b3 = nn.Conv2d(in_ch, 12, 3, padding=6, dilation=6)
        self.b4 = nn.Conv2d(in_ch, 12, 3, padding=12, dilation=12)
        self.merge = nn.Sequential(
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, out_ch, 3, padding=1),
            nn.GroupNorm(6, out_ch),
            nn.GELU(),
        )

    def forward(self, f: Tensor) -> Tensor:
        return self.merge(torch.cat((self.b1(f), self.b2(f), self.b3(f), self.b4(f)), dim=1))


class ChampionV3DinoReg(SegmentationModel):
    """DINOv2-ViT-L/14-reg4 + Rank-16 Attn/MLP LoRA + 8-ch Bayesian LLR Forensics."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 672,
        backbone: str = "dinov2_vitl14_reg",
        rank: int = 16,
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 14 or image_size % 14:
            raise ValueError("ChampionV3DinoReg image_size must be a multiple of 14.")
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

        # 12-ch patch cue: [z(SHC), z(inconsistency), z(srm), z(srm_std), 8 forensic channels]
        cue_ch = 4 + FORENSIC_V3_CHANNELS
        hid = 48
        self.cue_enc_v3 = conv_block(cue_ch, hid)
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

        self.forensic_pyr_v3 = DilatedForensicPyramidV3(FORENSIC_V3_CHANNELS, 24)
        self.fuse_v3 = conv_block(48 + 3 + 3 + 6 + 24, 48)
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
            forensic = images.new_zeros((b, FORENSIC_V3_CHANNELS, h, w))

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
                f_pool,
            ),
            dim=1,
        )
        e = self.cue_enc_v3(cue)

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

        f_hi = self.forensic_pyr_v3(forensic)
        fused = self.fuse_v3(torch.cat((x, images, noise_srm, noise_bayar, f_hi), dim=1))
        return self.out(fused)


class ChampionV3ConvNeXt(SegmentationModel):
    """ConvNeXt-V2-Large (198M) / Base (90M) FPN + 8-ch Bayesian LLR Forensics."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 640,
        variant: str = "large",
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 32 or image_size % 32:
            raise ValueError("ChampionV3ConvNeXt image_size must be a multiple of 32.")
        if variant not in ("large", "base"):
            raise ValueError(f"Unsupported ConvNeXt-V2 variant: {variant}")
        self.image_size = image_size
        self.variant = variant
        model_name = (
            "convnextv2_large.fcmae_ft_in22k_in1k_384"
            if variant == "large"
            else "convnextv2_base.fcmae_ft_in22k_in1k_384"
        )
        self.encoder = timm.create_model(model_name, pretrained=pretrained, features_only=True)
        if gradient_checkpointing and hasattr(self.encoder, "set_grad_checkpointing"):
            self.encoder.set_grad_checkpointing(True)

        c1, c2, c3, c4 = self.encoder.feature_info.channels()  # large: [192, 384, 768, 1536]
        fpn_dim = 224 if variant == "large" else 192

        self.srm = SRMFilter()
        self.bayar = BayarConv2d(3, 6)

        self.lat4 = nn.Sequential(nn.Conv2d(c4, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat3 = nn.Sequential(nn.Conv2d(c3, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat2 = nn.Sequential(nn.Conv2d(c2, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())
        self.lat1 = nn.Sequential(nn.Conv2d(c1, fpn_dim, 1), nn.GroupNorm(8, fpn_dim), nn.GELU())

        self.smooth3 = conv_block(fpn_dim, fpn_dim)
        self.smooth2 = conv_block(fpn_dim, fpn_dim)
        # 11-ch 1/4-res cue: [z(srm), z(srm_std), z(bayar), 8 Bayesian LLR forensic channels]
        self.cue4_enc = conv_block(3 + FORENSIC_V3_CHANNELS, 64)
        self.smooth1 = conv_block(fpn_dim * 2 + 64, 144)
        self.head_up = conv_block(144, 48)

        self.forensic_pyr_v3 = DilatedForensicPyramidV3(FORENSIC_V3_CHANNELS, 24)
        self.fuse_v3 = conv_block(48 + 3 + 3 + 6 + 24, 48)
        self.out = nn.Conv2d(48, 1, 1)

        self.register_buffer("pixel_mean", torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1))

    def forward(self, images: Tensor, forensic: Tensor | None = None) -> Tensor:
        b, _, h, w = images.shape
        if forensic is None:
            forensic = images.new_zeros((b, FORENSIC_V3_CHANNELS, h, w))

        x_norm = (images - self.pixel_mean) / self.pixel_std
        f1, f2, f3, f4 = self.encoder(x_norm)
        q_hw = f1.shape[-2:]

        p4 = self.lat4(f4)
        p3 = self.smooth3(self.lat3(f3) + F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p1_base = self.lat1(f1) + F.interpolate(p2, size=q_hw, mode="bilinear", align_corners=False)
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
                zscore_spatial(bayar_p),
                f_p,
            ),
            dim=1,
        )
        p1 = self.smooth1(torch.cat((p1_base, ms_ctx, self.cue4_enc(cue4)), dim=1))
        up = F.interpolate(p1, size=(h, w), mode="bilinear", align_corners=False)
        up = self.head_up(up)

        f_hi = self.forensic_pyr_v3(forensic)
        fused = self.fuse_v3(torch.cat((up, images, noise_srm, noise_bayar, f_hi), dim=1))
        return self.out(fused)


NATIVE_V3_CHANNELS = 20


class WideRobustResidualExpert(SegmentationModel):
    """Wide-context (192x192 crop, dilations 1/2/4/8) Bayesian-LLR native residual refiner."""

    def __init__(self, widths: tuple[int, ...] = (56, 88, 128, 176)) -> None:
        super().__init__()
        self.widths = widths
        self.stem = nn.Sequential(
            nn.Conv2d(NATIVE_V3_CHANNELS, widths[0], 3, padding=1),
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
        self.mid = nn.Sequential(
            ResBlockSE(widths[-1], dilation=1),
            ResBlockSE(widths[-1], dilation=2),
            ResBlockSE(widths[-1], dilation=4),
            ResBlockSE(widths[-1], dilation=8),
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
        # Correction head conditioned on decoder hidden + boundary prob + parent_norm + llr_17 + obs_strict
        self.correction = nn.Sequential(
            nn.Conv2d(widths[0] + 4, 56, 3, padding=1),
            nn.GroupNorm(8, 56),
            nn.SiLU(),
            nn.Conv2d(56, 1, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 4 or values.shape[1] != NATIVE_V3_CHANNELS:
            raise ValueError(f"Expected {NATIVE_V3_CHANNELS} native v3 channels, got {values.shape}")
        llr_17 = values[:, 14:15]
        obs_ch = values[:, 16:17]
        parent_norm = values[:, 17:18]
        skips = [self.stem(values)]
        for stage in self.down:
            skips.append(stage(skips[-1]))
        hidden = self.mid(skips.pop())
        for stage, skip in zip(self.up, reversed(skips)):
            hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hidden = stage(torch.cat((skip, hidden), dim=1))
        boundary = self.boundary(hidden)
        delta = self.correction(torch.cat((hidden, boundary.sigmoid(), parent_norm, llr_17, obs_ch), dim=1))
        return torch.cat((delta, boundary), dim=1)
