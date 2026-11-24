import torch
from torch import Tensor, nn


class SegmentationModel(nn.Module):
    def training_tensors(self) -> dict[str, Tensor]:
        tensors = {
            name: parameter for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        tensors.update(dict(self.named_buffers()))
        return tensors

    def trainable_state(self) -> dict[str, Tensor]:
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in self.training_tensors().items()
        }

    def load_trainable_state(self, state: dict[str, Tensor]) -> None:
        tensors = self.training_tensors()
        if tensors.keys() != state.keys():
            raise ValueError("Checkpoint tensor names do not match the model.")
        with torch.no_grad():
            for name, tensor in tensors.items():
                if tensor.shape != state[name].shape:
                    raise ValueError(f"Checkpoint shape mismatch: {name}")
                tensor.copy_(state[name])
