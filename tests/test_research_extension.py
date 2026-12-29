import torch
from torch import nn

from evaluation.explainability import compute_gradcam
from evaluation.robustness import corrupt_batch


def _normalize(images: torch.Tensor) -> torch.Tensor:
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (images - mean) / std


def test_zero_severity_corruption_preserves_inputs() -> None:
    images = _normalize(torch.rand(2, 3, 12, 12))
    for kind in ("gaussian_noise", "gaussian_blur"):
        corrupted = corrupt_batch(images, ["a.png", "b.png"], kind, 0.0)
        assert torch.allclose(corrupted, images, atol=1e-6)


def test_noise_corruption_is_reproducible_per_path() -> None:
    images = _normalize(torch.full((1, 3, 12, 12), 0.5))
    first = corrupt_batch(images, ["same.png"], "gaussian_noise", 0.05, seed=7)
    second = corrupt_batch(images, ["same.png"], "gaussian_noise", 0.05, seed=7)
    assert torch.equal(first, second)
    assert not torch.equal(first, images)


def test_gradcam_returns_normalized_heatmap() -> None:
    class TinyBinaryModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Linear(4, 1)

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            features = torch.relu(self.conv(image))
            return self.classifier(self.pool(features).flatten(1))

    model = TinyBinaryModel().eval()
    logits, heatmap = compute_gradcam(
        model,
        torch.rand(1, 3, 16, 16),
        model.conv,
        target_class=1,
    )
    assert logits.shape == (1, 1)
    assert heatmap.shape == (16, 16)
    assert torch.isfinite(heatmap).all()
    assert 0.0 <= heatmap.min() <= heatmap.max() <= 1.0
