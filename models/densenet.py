from typing import Literal

import torch
from torch import Tensor, nn
from torchvision.models import DenseNet169_Weights, densenet169


def build_densenet169(
    pretrained: bool = True,
    dropout: float = 0.4,
    binary_output: Literal["sigmoid", "logits"] = "sigmoid",
) -> nn.Module:
    weights = DenseNet169_Weights.DEFAULT if pretrained else None
    model = densenet169(weights=weights)

    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 1),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = not name.startswith("features.")


def unfreeze_top_fraction(model: nn.Module, fraction: float) -> None:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")

    named_parameters = list(model.named_parameters())
    start = int(len(named_parameters) * (1.0 - fraction))
    for index, (_, parameter) in enumerate(named_parameters):
        parameter.requires_grad = index >= start


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable

