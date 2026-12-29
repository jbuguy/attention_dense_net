from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import DenseNet169_Weights, densenet169

from models.attention import SpatialSelfAttention


class AttentionDenseNet169(nn.Module):
    """DenseNet-169 with spatial self-attention over its final feature map.

    This is a documented approximation of the paper's design: attention is
    applied to the final DenseNet feature map because the paper does not give
    a precise insertion point or a complete executable module specification.
    """

    def __init__(
        self,
        pretrained: bool = True,
        attention_channels: int = 32,
        hidden_size: int = 1024,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        weights = DenseNet169_Weights.DEFAULT if pretrained else None
        dense_net = densenet169(weights=weights)
        self.features = dense_net.features
        feature_channels = dense_net.classifier.in_features

        self.attention = SpatialSelfAttention(
            in_channels=feature_channels,
            attention_channels=attention_channels,
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(attention_channels),
            nn.Linear(attention_channels, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, images: Tensor) -> Tensor:
        features = self.features(images)
        features = F.relu(features, inplace=False)
        attended_features = self.attention(features)
        pooled = self.pool(attended_features).flatten(1)
        logits = self.classifier(pooled)
        if logits.shape != (images.shape[0], 1):
            raise AssertionError(f"Unexpected output shape: {tuple(logits.shape)}")
        return logits


def build_attention_densenet169(
    pretrained: bool = True,
    attention_channels: int = 32,
    hidden_size: int = 1024,
    dropout: float = 0.4,
    binary_output: Literal["sigmoid", "logits"] = "sigmoid",
) -> AttentionDenseNet169:
    return AttentionDenseNet169(
        pretrained=pretrained,
        attention_channels=attention_channels,
        hidden_size=hidden_size,
        dropout=dropout,
    )
