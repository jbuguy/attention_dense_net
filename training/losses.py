import torch
from torch import Tensor


def binary_cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    if logits.shape != (targets.shape[0], 1):
        raise AssertionError(
            f"Expected logits shape {(targets.shape[0], 1)}, got {tuple(logits.shape)}"
        )
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits.squeeze(1),
        targets.float(),
    )


def l1_l2_regularization(
    model: torch.nn.Module,
    l1_weight: float,
    l2_weight: float,
) -> Tensor:
    device = next(model.parameters()).device
    classifier = getattr(model, "classifier", None)
    if classifier is None:
        raise ValueError("Model must expose a classifier for kernel regularization")

    dense_layers = [
        module
        for module in classifier.modules()
        if isinstance(module, torch.nn.Linear)
    ]
    if not dense_layers:
        raise ValueError("Classifier contains no Linear layer to regularize")

    # The paper applies kernel regularization to its 1024-unit dense layer.
    # The baseline has only one linear classifier, so regularize that head.
    regularized_weight = dense_layers[0].weight
    return (
        l1_weight * regularized_weight.abs().sum()
        + l2_weight * regularized_weight.pow(2).sum()
    )

