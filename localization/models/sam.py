from pathlib import Path

import torch
from segment_anything import sam_model_registry
from segment_anything.modeling import Sam
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .base import SegmentationModel

class QVLoRA(nn.Module):
    def __init__(self, base: nn.Linear, rank: int) -> None:
        super().__init__()
        if rank < 1 or rank > base.in_features:
            raise ValueError("LoRA rank must be between 1 and the encoder dimension.")
        self.base = base
        self.q_a = nn.Linear(base.in_features, rank, bias=False)
        self.q_b = nn.Linear(rank, base.in_features, bias=False)
        self.v_a = nn.Linear(base.in_features, rank, bias=False)
        self.v_b = nn.Linear(rank, base.in_features, bias=False)
        nn.init.zeros_(self.q_b.weight)
        nn.init.zeros_(self.v_b.weight)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat(
            (q + self.q_b(self.q_a(x)), k, v + self.v_b(self.v_a(x))), dim=-1
        )


class PromptlessSAM(SegmentationModel):
    def __init__(
        self,
        sam: Sam,
        image_size: int = 512,
        rank: int = 8,
        prompt_tokens: int = 8,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        patch_size = sam.image_encoder.patch_embed.proj.stride[0]
        if image_size < patch_size or image_size % patch_size:
            raise ValueError("Image size must be a positive multiple of the SAM patch size.")
        if prompt_tokens < 1:
            raise ValueError("At least one learned prompt token is required.")
        self.sam = sam
        self.image_size = image_size
        self.gradient_checkpointing = gradient_checkpointing
        sam.requires_grad_(False)
        for block in sam.image_encoder.blocks:
            block.attn.qkv = QVLoRA(block.attn.qkv, rank)
        sam.mask_decoder.requires_grad_(True)
        sam.mask_decoder.iou_prediction_head.requires_grad_(False)
        for head in sam.mask_decoder.output_hypernetworks_mlps[1:]:
            head.requires_grad_(False)
        self.sparse_prompts = nn.Parameter(
            torch.empty(1, prompt_tokens, sam.prompt_encoder.embed_dim)
        )
        nn.init.normal_(self.sparse_prompts, std=0.02)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images shaped [B, 3, {self.image_size}, {self.image_size}].")
        encoder = self.sam.image_encoder
        x = (images * 255.0 - self.sam.pixel_mean) / self.sam.pixel_std
        x = encoder.patch_embed(x)
        if encoder.pos_embed is not None:
            pos = encoder.pos_embed
            if pos.shape[1:3] != x.shape[1:3]:
                pos = F.interpolate(
                    pos.permute(0, 3, 1, 2),
                    size=x.shape[1:3],
                    mode="bicubic",
                    align_corners=False,
                ).permute(0, 2, 3, 1)
            x = x + pos
        for block in encoder.blocks:
            if self.training and self.gradient_checkpointing:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        embeddings = encoder.neck(x.permute(0, 3, 1, 2))
        grid = (embeddings.shape[-2], embeddings.shape[-1])
        pe = self.sam.prompt_encoder.pe_layer(grid).unsqueeze(0).to(embeddings.dtype)
        dense = self.sam.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1)
        dense = dense.expand(1, -1, *grid).to(embeddings.dtype)
        masks = []
        # SAM's decoder batches prompts for one image, not independent images.
        for embedding in embeddings.split(1):
            mask, _ = self.sam.mask_decoder(
                image_embeddings=embedding,
                image_pe=pe,
                sparse_prompt_embeddings=self.sparse_prompts.to(embedding.dtype),
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            masks.append(mask)
        return F.interpolate(
            torch.cat(masks), size=images.shape[-2:], mode="bilinear", align_corners=False
        )

def build_sam_model(
    model_type: str,
    checkpoint_path: Path | None,
    image_size: int,
    rank: int,
    prompt_tokens: int,
    gradient_checkpointing: bool,
) -> PromptlessSAM:
    if model_type not in ("vit_b", "vit_l", "vit_h"):
        raise ValueError(f"Unsupported SAM model: {model_type}")
    if checkpoint_path is not None and not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")
    sam = sam_model_registry[model_type]()
    if checkpoint_path is not None:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        sam.load_state_dict(state, strict=True)
    return PromptlessSAM(sam, image_size, rank, prompt_tokens, gradient_checkpointing)
