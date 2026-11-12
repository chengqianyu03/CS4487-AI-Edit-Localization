from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor

from .models.base import SegmentationModel


class ModelEMA:
    def __init__(self, model: SegmentationModel, decay: float) -> None:
        if not 0 < decay < 1:
            raise ValueError("EMA decay must be in (0, 1).")
        self.decay = decay
        self.updates = 0
        self.parameter_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        self.shadow = {
            name: tensor.detach().clone() for name, tensor in model.training_tensors().items()
        }

    @torch.no_grad()
    def update(self, model: SegmentationModel) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for name, tensor in model.training_tensors().items():
            if name in self.parameter_names:
                self.shadow[name].lerp_(tensor.detach(), 1 - decay)
            else:
                # Keep current BatchNorm statistics instead of averaging them a second time.
                self.shadow[name].copy_(tensor)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay, "updates": self.updates,
            "shadow": {name: tensor.cpu().clone() for name, tensor in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        if state["decay"] != self.decay or self.shadow.keys() != state["shadow"].keys():
            raise ValueError("EMA checkpoint configuration or tensor names differ.")
        for name, tensor in self.shadow.items():
            if tensor.shape != state["shadow"][name].shape:
                raise ValueError(f"EMA checkpoint shape mismatch: {name}")
            tensor.copy_(state["shadow"][name])
        self.updates = state["updates"]

    @contextmanager
    def apply(self, model: SegmentationModel) -> Iterator[None]:
        original = {
            name: tensor.detach().clone() for name, tensor in model.training_tensors().items()
        }
        model.load_trainable_state(self.shadow)
        try:
            yield
        finally:
            model.load_trainable_state(original)
