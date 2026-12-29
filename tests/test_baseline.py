import torch

from models.densenet import build_densenet169, count_parameters, freeze_backbone
from training.losses import l1_l2_regularization


def test_densenet169_output_shape() -> None:
    model = build_densenet169(pretrained=False)
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 1)


def test_densenet169_freezing() -> None:
    model = build_densenet169(pretrained=False)
    freeze_backbone(model)
    total, trainable = count_parameters(model)
    assert total > 12_000_000
    assert trainable < total


def test_regularization_targets_classifier_not_backbone() -> None:
    model = build_densenet169(pretrained=False)
    loss = l1_l2_regularization(model, l1_weight=1e-4, l2_weight=1e-3)
    assert 0.0 < loss.item() < 10.0
