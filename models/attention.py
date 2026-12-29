import math

import torch
from torch import Tensor, nn


class SpatialSelfAttention(nn.Module):
    """Scaled dot-product self-attention over a convolutional feature map.

    The module maps an input ``B x C x H x W`` tensor to
    ``B x attention_channels x H x W``. Spatial token count is ``H * W``.
    """

    def __init__(self, in_channels: int, attention_channels: int = 32) -> None:
        super().__init__()
        if in_channels <= 0 or attention_channels <= 0:
            raise ValueError("Channel counts must be positive")

        self.in_channels = in_channels
        self.attention_channels = attention_channels
        self.query = nn.Conv2d(in_channels, attention_channels, kernel_size=1, bias=False)
        self.key = nn.Conv2d(in_channels, attention_channels, kernel_size=1, bias=False)
        self.value = nn.Conv2d(in_channels, attention_channels, kernel_size=1, bias=False)
        self.skip_projection = nn.Conv2d(in_channels, attention_channels, kernel_size=1, bias=False)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4:
            raise AssertionError(
                f"Expected a BxCxHxW feature map, got shape {tuple(features.shape)}"
            )
        if features.shape[1] != self.in_channels:
            raise AssertionError(
                f"Expected {self.in_channels} input channels, got {features.shape[1]}"
            )

        batch_size, _, height, width = features.shape
        query = self.query(features).flatten(2).transpose(1, 2)
        key = self.key(features).flatten(2)
        value = self.value(features).flatten(2).transpose(1, 2)

        with torch.amp.autocast(device_type=features.device.type, enabled=False):
            attention_scores = torch.bmm(query.float(), key.float())
            attention_scores = attention_scores / math.sqrt(self.attention_channels)
            attention_weights = torch.softmax(attention_scores, dim=-1)
            context = torch.bmm(attention_weights, value.float())
        context = context.to(dtype=value.dtype)
        context = context.transpose(1, 2).reshape(
            batch_size,
            self.attention_channels,
            height,
            width,
        )
        output = context + self.skip_projection(features)

        if output.shape != (batch_size, self.attention_channels, height, width):
            raise AssertionError(f"Unexpected attention output shape: {tuple(output.shape)}")
        return output
