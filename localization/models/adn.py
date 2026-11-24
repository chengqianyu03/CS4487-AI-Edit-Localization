import os
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .base import SegmentationModel


DINOV2_SMALL_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def dinov2_repo(arch: str) -> Path:
    if os.environ.get("DINOV2_REPO"):
        return Path(os.environ["DINOV2_REPO"])
    hub = Path(torch.hub.get_dir())
    pinned = hub / f"facebookresearch_dinov2_{DINOV2_SMALL_REVISION}"
    return pinned if arch == "dinov2_vits14" and pinned.is_dir() else hub / "facebookresearch_dinov2_main"


def load_dinov2(arch: str = "dinov2_vitb14", pretrained: bool = True) -> nn.Module:
    repo = dinov2_repo(arch)
    if repo.is_dir():
        return torch.hub.load(str(repo), arch, source="local", pretrained=pretrained)
    if arch == "dinov2_vits14":
        return torch.hub.load(f"facebookresearch/dinov2:{DINOV2_SMALL_REVISION}", arch, pretrained=pretrained,
                              trust_repo=True, skip_validation=True)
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
    """Lightweight ADN + DINOv2-Small (ViT-S/14, 22M) + Native Forensic Fusion."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 448,
        rank: int = 8,
        pretrained: bool = True,
        gradient_checkpointing: bool = False,
        taps: tuple[int, ...] = (2, 5, 8, 11),
    ) -> None:
        super().__init__()
        if image_size < 14 or image_size % 14:
            raise ValueError("ADN DINOv2-Small image_size must be a positive multiple of 14.")
        self.image_size = image_size
        self.rank = rank
        self.gradient_checkpointing = gradient_checkpointing
        self.taps = tuple(taps)

        self.vit = load_dinov2("dinov2_vits14", pretrained=pretrained)
        self.vit.requires_grad_(False)
        for blk in self.vit.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank)

        dim = self.vit.embed_dim  # 384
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


class ADNDinoPro(SegmentationModel):
    """High-capacity Forensic + Register-DINOv2 (ViT-S/14-reg or ViT-B/14-reg) with Full Attn+MLP LoRA & Dilated Forensic Pyramid."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 448,
        rank: int = 16,
        backbone: str = "dinov2_vits14_reg",
        pretrained: bool = True,
        gradient_checkpointing: bool = False,
        taps: tuple[int, ...] = (2, 5, 8, 11),
    ) -> None:
        super().__init__()
        if image_size < 14 or image_size % 14:
            raise ValueError("ADNDinoPro image_size must be a positive multiple of 14.")
        self.image_size = image_size
        self.rank = rank
        self.backbone = backbone
        self.gradient_checkpointing = gradient_checkpointing
        self.taps = tuple(taps)

        self.vit = load_dinov2(backbone, pretrained=pretrained)
        self.vit.requires_grad_(False)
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
        self.reduce = nn.Conv2d(dim * len(self.taps), 256, 1)
        self.shc = SHC(dim, num_prototypes=16)
        self.srm = SRMFilter()

        cue_ch = 6
        hid = 32
        self.cue_enc = conv_block(cue_ch, hid)
        self.film0 = nn.Conv2d(hid, 2 * 160, 1)
        self.film1 = nn.Conv2d(hid, 2 * 112, 1)
        nn.init.zeros_(self.film0.weight)
        nn.init.zeros_(self.film0.bias)
        nn.init.zeros_(self.film1.weight)
        nn.init.zeros_(self.film1.bias)

        self.proj = nn.Sequential(nn.Conv2d(256, 160, 1), nn.GroupNorm(8, 160), nn.GELU())
        self.b1 = conv_block(160, 112)
        self.b2 = conv_block(112, 64)
        self.b3 = conv_block(64, 32)

        # Multi-scale dilated forensic pyramid (receptive fields 3x3, 7x7, 13x13) for scale-invariant boundary continuity
        self.forensic_b1 = nn.Conv2d(3, 8, 3, padding=1, dilation=1)
        self.forensic_b2 = nn.Conv2d(3, 8, 3, padding=3, dilation=3)
        self.forensic_b3 = nn.Conv2d(3, 8, 3, padding=6, dilation=6)
        self.forensic_merge = nn.Sequential(
            nn.GroupNorm(8, 24),
            nn.GELU(),
            nn.Conv2d(24, 12, 3, padding=1),
            nn.GELU(),
        )
        self.fuse = conv_block(32 + 3 + 3 + 12, 32)
        self.out = nn.Conv2d(32, 1, 1)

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
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images shaped [B, 3, {self.image_size}, {self.image_size}].")
        if forensic is None:
            forensic = images.new_zeros((images.shape[0], 3, self.image_size, self.image_size))
        elif self.training:
            b = images.shape[0]
            keep = (torch.rand((b, 1, 1, 1), device=images.device) >= 0.30).to(forensic.dtype)
            forensic = forensic * keep
            inject = (torch.rand((b, 1, 1, 1), device=images.device) < 0.25).to(forensic.dtype) * keep
            floor = torch.empty((b, 1, 1, 1), device=images.device, dtype=forensic.dtype).uniform_(0.01, 0.08) * inject
            jit = torch.empty_like(forensic[:, 0:1]).uniform_(0.6, 1.4)
            noisy_inv = (forensic[:, 0:1] + floor * jit).clamp(0.0, 1.0)
            unc = forensic[:, 2:3]
            noisy_rate = torch.where(unc > 0.05, (noisy_inv / unc.clamp_min(0.05)).clamp(0.0, 1.0), torch.zeros_like(unc))
            forensic = torch.cat((noisy_inv, noisy_rate, unc), dim=1)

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

        f_pyr = torch.cat(
            (self.forensic_b1(forensic), self.forensic_b2(forensic), self.forensic_b3(forensic)),
            dim=1,
        )
        f_hi = self.forensic_merge(f_pyr)
        x = torch.cat((x, images, noise_hi, f_hi), dim=1)
        x = self.fuse(x)
        return self.out(x)


class ADNDinoCleanScale(SegmentationModel):
    """Clean scaled-up replica of the 0.96495 ADNDinoSmall recipe for Base-Reg (86M) & Large-Reg (304M)."""

    accepts_forensic = True

    def __init__(
        self,
        image_size: int = 448,
        rank: int = 8,
        backbone: str = "dinov2_vitb14_reg",
        pretrained: bool = True,
        gradient_checkpointing: bool = True,
        taps: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if image_size < 14 or image_size % 14:
            raise ValueError("ADNDinoCleanScale image_size must be a positive multiple of 14.")
        self.image_size = image_size
        self.rank = rank
        self.backbone = backbone
        self.gradient_checkpointing = gradient_checkpointing

        self.vit = load_dinov2(backbone, pretrained=pretrained)
        self.vit.requires_grad_(False)
        depth = len(self.vit.blocks)
        self.taps = tuple(taps) if taps is not None else ((5, 11, 17, 23) if depth == 24 else (2, 5, 8, 11))
        alpha = float(rank * 2)
        for blk in self.vit.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank, alpha=alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank, alpha=alpha)
        if getattr(self.vit, "register_tokens", None) is not None:
            self.vit.register_tokens.requires_grad_(True)

        dim = self.vit.embed_dim  # 768 for Base, 1024 for Large
        self.num_reg = int(getattr(self.vit, "num_register_tokens", 0))
        self.reduce = nn.Conv2d(dim * len(self.taps), 256, 1)
        self.shc = SHC(dim, num_prototypes=12)
        self.srm = SRMFilter()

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
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images shaped [B, 3, {self.image_size}, {self.image_size}].")
        if forensic is None:
            forensic = images.new_zeros((images.shape[0], 3, self.image_size, self.image_size))
        elif self.training:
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
