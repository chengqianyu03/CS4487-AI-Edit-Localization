import os
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .base import SegmentationModel


def load_dinov2(arch: str = "dinov2_vitb14", pretrained: bool = True) -> nn.Module:
    repo = Path(
        os.environ.get(
            "DINOV2_REPO",
            Path.home() / ".cache" / "torch" / "hub" / "facebookresearch_dinov2_main",
        )
    )
    if repo.is_dir():
        return torch.hub.load(str(repo), arch, source="local", pretrained=pretrained)
    return torch.hub.load("facebookresearch/dinov2", arch, pretrained=pretrained)


def load_dinov2_vitb14(pretrained: bool = True) -> nn.Module:
    arch = os.environ.get("DINOV2_ARCH", "dinov2_vitb14")
    return load_dinov2(arch, pretrained=pretrained)


class LoRALinear(nn.Module):
    """Frozen linear layer with a low-rank trainable residual adapter."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank < 1 or rank > min(base.in_features, base.out_features):
            raise ValueError("Invalid LoRA rank.")
        self.base = base
        self.base.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.normal_(self.lora_a, std=0.02)
        nn.init.zeros_(self.lora_b)
        self.scale = alpha / rank

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


class SRMFilter(nn.Module):
    """Fixed high-pass forensic filters (SRM) for pixel-level edit artifacts."""

    def __init__(self) -> None:
        super().__init__()
        q1 = [[0, 0, 0, 0, 0],
              [0, -1, 2, -1, 0],
              [0, 2, -4, 2, 0],
              [0, -1, 2, -1, 0],
              [0, 0, 0, 0, 0]]
        q2 = [[-1, 2, -2, 2, -1],
              [2, -6, 8, -6, 2],
              [-2, 8, -12, 8, -2],
              [2, -6, 8, -6, 2],
              [-1, 2, -2, 2, -1]]
        q3 = [[0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0],
              [0, 1, -2, 1, 0],
              [0, 0, 0, 0, 0],
              [0, 0, 0, 0, 0]]
        kernels = torch.tensor([q1, q2, q3], dtype=torch.float32)
        kernels[0] /= 4.0
        kernels[1] /= 12.0
        kernels[2] /= 2.0
        weight = kernels.unsqueeze(1).repeat(1, 3, 1, 1) / 3.0
        self.register_buffer("weight", weight)

    def forward(self, images: Tensor) -> Tensor:
        return F.conv2d(images, self.weight, padding=2).clamp(-1.0, 1.0)


class SHC(nn.Module):
    """Semantic Hesitation Codebook: soft prototype entropy per patch."""

    def __init__(self, dim: int, num_prototypes: int = 12, tau: float = 0.07) -> None:
        super().__init__()
        self.protos = nn.Parameter(torch.randn(num_prototypes, dim) * 0.02)
        self.log_tau = nn.Parameter(torch.tensor(float(torch.tensor(tau).log())))

    def forward(self, feat: Tensor) -> Tensor:
        protos = F.normalize(self.protos, dim=1)
        sim = torch.einsum("bdhw,kd->bkhw", feat, protos)
        tau = self.log_tau.exp().clamp(0.02, 0.5)
        prob = torch.softmax(sim / tau, dim=1)
        entropy = -(prob * (prob + 1e-9).log()).sum(1, keepdim=True)
        return entropy / float(torch.tensor(float(protos.shape[0])).log())


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.GroupNorm(8, out_ch),
        nn.GELU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.GroupNorm(8, out_ch),
        nn.GELU(),
    )


def local_inconsistency(feat: Tensor) -> Tensor:
    """Mean (1 - cosine similarity) between each patch and its 3x3 spatial neighbors."""
    unfolded = F.unfold(feat, kernel_size=3, padding=1)
    b, d, h, w = feat.shape
    neighbors = unfolded.view(b, d, 9, h, w)
    cos = (feat.unsqueeze(2) * neighbors).sum(dim=1)
    return (1.0 - cos).mean(dim=1, keepdim=True)


def zscore_spatial(x: Tensor) -> Tensor:
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True, unbiased=False)
    return (x - mean) / (std + 1e-6)


class ADNDinoLoRA(SegmentationModel):
    """ADN + DINOv2 LoRA adapted for single-image AI-edit localization."""

    def __init__(
        self,
        image_size: int = 448,
        rank: int = 8,
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
        taps: tuple[int, ...] = (2, 5, 8, 11),
    ) -> None:
        super().__init__()
        if image_size < 14 or image_size % 14:
            raise ValueError("ADN DINOv2 image_size must be a positive multiple of 14 (e.g. 448 or 518).")
        self.image_size = image_size
        self.rank = rank
        self.gradient_checkpointing = gradient_checkpointing
        self.taps = tuple(taps)

        self.vit = load_dinov2_vitb14(pretrained=pretrained)
        self.vit.requires_grad_(False)
        for blk in self.vit.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank)

        dim = self.vit.embed_dim
        self.reduce = nn.Conv2d(dim * len(self.taps), dim, 1)
        self.shc = SHC(dim, num_prototypes=12)
        self.srm = SRMFilter()

        cue_ch = 4  # [SHC hesitation A, spatial inconsistency D, SRM energy, SRM std]
        hid = 32
        self.cue_enc = conv_block(cue_ch, hid)
        self.film0 = nn.Conv2d(hid, 2 * 192, 1)
        self.film1 = nn.Conv2d(hid, 2 * 128, 1)
        nn.init.zeros_(self.film0.weight)
        nn.init.zeros_(self.film0.bias)
        nn.init.zeros_(self.film1.weight)
        nn.init.zeros_(self.film1.bias)

        self.proj = nn.Sequential(nn.Conv2d(dim, 192, 1), nn.GroupNorm(8, 192), nn.GELU())
        self.b1 = conv_block(192, 128)
        self.b2 = conv_block(128, 96)
        self.b3 = conv_block(96, 64)
        self.fuse = conv_block(64 + 3 + 3, 48)  # +3 RGB skip, +3 SRM forensic noise skip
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
        collected: list[Tensor] = []
        for idx, blk in enumerate(self.vit.blocks):
            if self.training and self.gradient_checkpointing:
                tokens = checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
            if idx in tap_set:
                normed = self.vit.norm(tokens)[:, 1:]
                feat = normed.reshape(b, gh, gw, -1).permute(0, 3, 1, 2).contiguous()
                collected.append(feat)
        last_norm = F.normalize(collected[-1], dim=1)
        return collected, last_norm

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images shaped [B, 3, {self.image_size}, {self.image_size}].")
        x_norm = (images - self.pixel_mean) / self.pixel_std
        taps, last_feat = self._forward_vit_taps(x_norm)
        g = last_feat.shape[-1]

        feat = F.normalize(self.reduce(torch.cat(taps, dim=1)), dim=1)
        noise_hi = self.srm(images)
        noise_energy = noise_hi.abs().mean(dim=1, keepdim=True)
        noise_pool = F.adaptive_avg_pool2d(noise_energy, (g, g))
        noise_sq = F.adaptive_avg_pool2d(noise_energy.square(), (g, g))
        noise_std = (noise_sq - noise_pool.square()).clamp_min(0.0).sqrt()

        hesitation = self.shc(last_feat.detach())
        inconsistency = local_inconsistency(last_feat.detach())
        cue = torch.cat(
            (
                zscore_spatial(hesitation),
                zscore_spatial(inconsistency),
                zscore_spatial(noise_pool),
                zscore_spatial(noise_std),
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
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = self.b3(x)
        x = torch.cat((x, images, noise_hi), dim=1)
        x = self.fuse(x)
        return self.out(x)


class ADNDinoSmall(SegmentationModel):
    """ADN with a ViT backbone and native forensic fusion."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 448,
        rank: int = 8,
        pretrained: bool = True,
        gradient_checkpointing: bool = False,
        taps: tuple[int, ...] = (2, 5, 8, 11),
        *,
        dinov3_variant: str | None = None,
        lora_alpha: float = 16.0,
        lora_ffn: bool = False,
        weights_dir: Path = Path("checkpoints") / "backbones",
    ) -> None:
        super().__init__()
        if lora_ffn and dinov3_variant != "small_plus":
            raise ValueError("Feed-forward LoRA requires the DINOv3 Small Plus backbone.")
        self.dinov3 = dinov3_variant is not None
        patch_size = 16 if self.dinov3 else 14
        if image_size < patch_size or image_size % patch_size:
            raise ValueError(f"ADN image_size must be a positive multiple of {patch_size}.")
        self.image_size = image_size
        self.rank = rank
        self.gradient_checkpointing = gradient_checkpointing
        self.taps = tuple(taps)

        if self.dinov3:
            import timm

            model_name, weights_name = {
                "small": ("vit_small_patch16_dinov3.lvd1689m", "dinov3_vits16_lvd1689m.safetensors"),
                "small_plus": (
                    "vit_small_plus_patch16_dinov3.lvd1689m",
                    "dinov3_vits16plus_lvd1689m.safetensors",
                ),
                "base": (
                    "vit_base_patch16_dinov3.lvd1689m",
                    "dinov3_vitb16_lvd1689m.safetensors",
                ),
            }[dinov3_variant]
            weights = weights_dir / weights_name
            overlay = {"file": str(weights)} if weights.is_file() else None
            self.vit = timm.create_model(
                model_name,
                pretrained=pretrained,
                pretrained_cfg_overlay=overlay,
                img_size=image_size,
                num_classes=0,
            )
            self.vit.set_grad_checkpointing(gradient_checkpointing)
        else:
            self.vit = load_dinov2("dinov2_vits14", pretrained=pretrained)
        self.vit.requires_grad_(False)
        for block in self.vit.blocks:
            block.attn.qkv = LoRALinear(block.attn.qkv, rank=rank, alpha=lora_alpha)
            block.attn.proj = LoRALinear(block.attn.proj, rank=rank, alpha=lora_alpha)
            if lora_ffn:
                for name in ("fc1_g", "fc1_x", "fc2"):
                    linear = getattr(block.mlp, name)
                    setattr(block.mlp, name, LoRALinear(linear, rank=rank, alpha=lora_alpha))

        dim = self.vit.embed_dim
        self.reduce = nn.Conv2d(dim * len(self.taps), 256, 1)
        self.shc = SHC(dim, num_prototypes=12)
        self.srm = SRMFilter()

        # 6-channel patch cue: [SHC A, spatial inconsistency D, SRM energy, SRM std, inv_rate, unc_mask]
        cue_ch = 6
        hid = 24
        self.cue_enc = conv_block(cue_ch, hid)
        self.film0 = nn.Conv2d(hid, 2 * 128, 1)
        self.film1 = nn.Conv2d(hid, 2 * 96, 1)
        nn.init.zeros_(self.film0.weight)
        nn.init.zeros_(self.film0.bias)
        nn.init.zeros_(self.film1.weight)
        nn.init.zeros_(self.film1.bias)

        self.proj = nn.Sequential(nn.Conv2d(256, 128, 1), nn.GroupNorm(8, 128), nn.GELU())
        self.b1 = conv_block(128, 96)
        self.b2 = conv_block(96, 64)
        self.b3 = conv_block(64, 32)
        # Full-res skip fuses decoder (32) + RGB (3) + SRM (3) + multi-scale native forensic (6)
        self.forensic_stem = nn.Sequential(
            nn.Conv2d(3, 16, 5, padding=2),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 6, 3, padding=1),
            nn.GELU(),
        )
        self.fuse = conv_block(32 + 3 + 3 + 6, 32)
        self.out = nn.Conv2d(32, 1, 1)

        self.register_buffer("pixel_mean", torch.tensor((0.485, 0.456, 0.406)).reshape(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor((0.229, 0.224, 0.225)).reshape(1, 3, 1, 1))

    @staticmethod
    def _film(x: Tensor, params: Tensor) -> Tensor:
        a, b = params.chunk(2, dim=1)
        return x * (1.0 + torch.tanh(a)) + b

    def _forward_vit_taps(self, x: Tensor) -> tuple[list[Tensor], Tensor]:
        if self.dinov3:
            features = self.vit.forward_intermediates(
                x, indices=self.taps, norm=True, intermediates_only=True,
            )
            return features, F.normalize(features[-1], dim=1)

        b, _, h, w = x.shape
        gh, gw = h // 14, w // 14
        tokens = self.vit.prepare_tokens_with_masks(x, None)
        tap_set = set(self.taps)
        collected: list[Tensor] = []
        for idx, blk in enumerate(self.vit.blocks):
            if self.training and self.gradient_checkpointing:
                tokens = checkpoint(blk, tokens, use_reentrant=False)
            else:
                tokens = blk(tokens)
            if idx in tap_set:
                normed = self.vit.norm(tokens)[:, 1:]
                feat = normed.reshape(b, gh, gw, -1).permute(0, 3, 1, 2).contiguous()
                collected.append(feat)
        last_norm = F.normalize(collected[-1], dim=1)
        return collected, last_norm

    def forward(self, images: Tensor, forensic: Tensor | None = None) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images shaped [B, 3, {self.image_size}, {self.image_size}].")
        if forensic is None:
            forensic = images.new_zeros((images.shape[0], 3, self.image_size, self.image_size))
        elif self.training:
            # 20% Forensic Modality Dropout so the DINOv2-Small + SRM branch learns strong semantics
            keep = (torch.rand((images.shape[0], 1, 1, 1), device=images.device) >= 0.20).to(forensic.dtype)
            forensic = forensic * keep

        x_norm = (images - self.pixel_mean) / self.pixel_std
        taps, last_feat = self._forward_vit_taps(x_norm)
        g = last_feat.shape[-1]

        feat = F.normalize(self.reduce(torch.cat(taps, dim=1)), dim=1)
        noise_hi = self.srm(images)
        noise_energy = noise_hi.abs().mean(dim=1, keepdim=True)
        noise_pool = F.adaptive_avg_pool2d(noise_energy, (g, g))
        noise_sq = F.adaptive_avg_pool2d(noise_energy.square(), (g, g))
        noise_std = (noise_sq - noise_pool.square()).clamp_min(0.0).sqrt()

        inv_pool = F.adaptive_avg_pool2d(forensic[:, 1:2], (g, g))
        unc_pool = F.adaptive_avg_pool2d(forensic[:, 2:3], (g, g))

        hesitation = self.shc(last_feat.detach())
        inconsistency = local_inconsistency(last_feat.detach())
        cue = torch.cat(
            (
                zscore_spatial(hesitation),
                zscore_spatial(inconsistency),
                zscore_spatial(noise_pool),
                zscore_spatial(noise_std),
                inv_pool * 2.0 - 1.0,
                unc_pool * 2.0 - 1.0,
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
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = self.b3(x)
        f_hi = self.forensic_stem(forensic)
        x = torch.cat((x, images, noise_hi, f_hi), dim=1)
        x = self.fuse(x)
        return self.out(x)
