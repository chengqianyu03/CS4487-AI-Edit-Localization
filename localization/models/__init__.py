from pathlib import Path

from .base import SegmentationModel


def build_model(
    architecture: str,
    image_size: int,
    checkpoint_path: Path | None = None,
    pretrained: bool = False,
    weights_dir: Path = Path("checkpoints") / "backbones",
    encoder: str = "resnet18",
    model_type: str = "vit_h",
    rank: int = 8,
    prompt_tokens: int = 8,
    gradient_checkpointing: bool = True,
) -> SegmentationModel:
    if architecture == "unet":
        if checkpoint_path is not None:
            raise ValueError("U-Net does not use --checkpoint; its encoder uses torchvision weights.")
        from .unet import ResNetUNet

        return ResNetUNet(encoder, image_size, pretrained, weights_dir)
    if architecture == "sam":
        from .sam import build_sam_model

        return build_sam_model(
            model_type, checkpoint_path, image_size, rank, prompt_tokens, gradient_checkpointing
        )
    if architecture == "adn":
        from .adn import ADNDinoLoRA

        return ADNDinoLoRA(
            image_size=image_size,
            rank=rank,
            pretrained=pretrained,
            gradient_checkpointing=gradient_checkpointing,
        )
    if architecture == "adn_small":
        from .adn import ADNDinoSmall

        return ADNDinoSmall(
            image_size=image_size,
            rank=rank,
            pretrained=pretrained,
            gradient_checkpointing=gradient_checkpointing,
        )
    if architecture in ("adn_pro_s", "adn_pro_b"):
        from .adn import ADNDinoPro

        backbone = "dinov2_vits14_reg" if architecture == "adn_pro_s" else "dinov2_vitb14_reg"
        return ADNDinoPro(
            image_size=image_size,
            rank=rank,
            backbone=backbone,
            pretrained=pretrained,
            gradient_checkpointing=gradient_checkpointing,
        )
    if architecture in ("adn_clean_b", "adn_clean_l"):
        from .adn import ADNDinoCleanScale

        backbone = "dinov2_vitb14_reg" if architecture == "adn_clean_b" else "dinov2_vitl14_reg"
        return ADNDinoCleanScale(
            image_size=image_size,
            rank=rank,
            backbone=backbone,
            pretrained=pretrained,
            gradient_checkpointing=gradient_checkpointing,
        )
    if architecture in ("convnext_b", "convnext_t"):
        from .convnext import ConvNeXtForensicPyramid

        variant = "base" if architecture == "convnext_b" else "tiny"
        return ConvNeXtForensicPyramid(
            image_size=image_size,
            variant=variant,
            pretrained=pretrained,
            gradient_checkpointing=gradient_checkpointing,
        )
    raise ValueError(f"Unsupported architecture: {architecture}")
