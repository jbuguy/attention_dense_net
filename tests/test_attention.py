import pytest
import torch

from models.attention import SpatialSelfAttention
from models.attention_densenet import build_attention_densenet169
from models.densenet import freeze_backbone, unfreeze_top_fraction


def test_spatial_attention_preserves_feature_map_dimensions() -> None:
    module = SpatialSelfAttention(in_channels=12, attention_channels=32)
    features = torch.randn(2, 12, 5, 7, requires_grad=True)
    output = module(features)

    assert output.shape == (2, 32, 5, 7)
    output.mean().backward()
    assert features.grad is not None
    assert module.query.weight.grad is not None


def test_spatial_attention_rejects_wrong_channel_count() -> None:
    module = SpatialSelfAttention(in_channels=12, attention_channels=32)
    with pytest.raises(AssertionError, match="input channels"):
        module(torch.randn(1, 10, 5, 5))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_spatial_attention_is_finite_under_cuda_autocast() -> None:
    module = SpatialSelfAttention(in_channels=64, attention_channels=32).cuda()
    features = torch.randn(2, 64, 7, 7, device="cuda") * 500
    with torch.amp.autocast("cuda"):
        output = module(features)
    assert torch.isfinite(output).all()


def test_attention_densenet_output_shape() -> None:
    model = build_attention_densenet169(pretrained=False)
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, 1)


def test_freezing_keeps_attention_and_classifier_trainable() -> None:
    model = build_attention_densenet169(pretrained=False)
    freeze_backbone(model)
    assert not any(parameter.requires_grad for parameter in model.features.parameters())
    assert all(parameter.requires_grad for parameter in model.attention.parameters())
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())

    unfreeze_top_fraction(model, 1.0)
    assert all(parameter.requires_grad for parameter in model.parameters())
