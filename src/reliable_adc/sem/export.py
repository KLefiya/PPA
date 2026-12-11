"""Export a trained SEM classifier to ONNX for the C++ runtime.

The exported graph takes what the C++ side has after cropping and resizing to the
cache resolution, ``uint8 [N, 256, 256]``, and returns calibrated probabilities
``[N, K]``. Everything in between (antialiased resize to the model size, ImageNet
normalisation, the network, temperature scaling, softmax) lives inside the graph,
so Python and C++ share one definition of preprocessing.

The antialiased bilinear resize used in training has no TorchScript-exporter
symbolic, so the torch.export-based exporter (``dynamo=True``, opset 18) is used.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from reliable_adc.sem.augment import to_input
from reliable_adc.sem.models import SemClassifier


class DeployModel(nn.Module):
    def __init__(self, model: SemClassifier, image_size: int, temperature: float = 1.0) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.model = model.eval()
        self.image_size = image_size
        self.temperature = float(temperature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(to_input(x, self.image_size))
        return torch.softmax(logits / self.temperature, dim=1)


def export_onnx(deploy: DeployModel, path: Path, cache_size: int = 256) -> Path:
    deploy = deploy.eval()
    example = torch.zeros(2, cache_size, cache_size, dtype=torch.uint8)
    batch = torch.export.Dim("batch", min=1, max=1024)
    torch.onnx.export(
        deploy,
        (example,),
        str(path),
        dynamo=True,
        opset_version=18,
        input_names=["image"],
        output_names=["proba"],
        dynamic_shapes=({0: batch},),
        external_data=False,
    )
    return path
