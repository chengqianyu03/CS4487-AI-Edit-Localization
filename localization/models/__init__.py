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
    lora_alpha: float = 16.0,
    lora_ffn: bool = False,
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
    forensic_backbones = {
        "adn_small": None,
        "adn_dinov3_small": "small",
        "adn_dinov3_small_plus": "small_plus",
        "adn_dinov3_base": "base",
    }
    if architecture in forensic_backbones:
        from .adn import ADNDinoSmall

        return ADNDinoSmall(
            image_size=image_size,
            rank=rank,
            pretrained=pretrained,
            gradient_checkpointing=gradient_checkpointing,
            dinov3_variant=forensic_backbones[architecture],
            lora_alpha=lora_alpha,
            lora_ffn=lora_ffn,
            weights_dir=weights_dir,
        )
    raise ValueError(f"Unsupported architecture: {architecture}")
