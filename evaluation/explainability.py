import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
import yaml

from datasets.factory import build_solar_dataset
from datasets.transforms import build_eval_transform
from evaluation.evaluate import CLASS_NAMES, _build_model
from utils.data_loader import resolve_num_workers


def compute_gradcam(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_layer: torch.nn.Module,
    target_class: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Grad-CAM expects one image with shape 1xCxHxW")
    if target_class not in (0, 1):
        raise ValueError("target_class must be 0 or 1")

    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def capture_activation(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda gradient: gradients.__setitem__("value", gradient))

    handle = target_layer.register_forward_hook(capture_activation)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image)
        if logits.shape != (1, 1):
            raise AssertionError(f"Expected one binary logit, got {tuple(logits.shape)}")
        score = logits[0, 0] if target_class == 1 else -logits[0, 0]
        score.backward()
    finally:
        handle.remove()

    if "value" not in activations or "value" not in gradients:
        raise RuntimeError("Grad-CAM failed to capture activations or gradients")

    activation = activations["value"]
    gradient = gradients["value"]
    channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
    heatmap = F.relu((channel_weights * activation).sum(dim=1, keepdim=True))
    heatmap = F.interpolate(
        heatmap,
        size=image.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    minimum = heatmap.min()
    maximum = heatmap.max()
    heatmap = (heatmap - minimum) / (maximum - minimum).clamp_min(1e-8)
    return logits.detach(), heatmap.detach()


def _target_layer(model_name: str, model: torch.nn.Module) -> torch.nn.Module:
    return model.attention if model_name == "attention" else model.features


def _denormalize(image: torch.Tensor) -> torch.Tensor:
    mean = image.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (image * std + mean).clamp(0.0, 1.0)


def generate_gradcam_figure(
    model_name: str,
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    output_file: Path,
    examples_per_kind: int = 3,
) -> dict[str, int]:
    model.eval()
    target_layer = _target_layer(model_name, model)
    selected: list[dict[str, object]] = []
    counts = {"correct": 0, "incorrect": 0}

    for index in range(len(dataset)):
        image, true_label, path = dataset[index]
        input_tensor = image.unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(input_tensor)
        predicted_label = int(logits.item() >= 0.0)
        correct = predicted_label == true_label

        kind = "correct" if correct else "incorrect"
        if counts[kind] >= examples_per_kind:
            continue

        _, heatmap = compute_gradcam(
            model,
            input_tensor,
            target_layer,
            target_class=predicted_label,
        )
        selected.append(
            {
                "image": _denormalize(image).cpu(),
                "heatmap": heatmap.cpu(),
                "true_label": true_label,
                "predicted_label": predicted_label,
                "path": path,
                "kind": kind,
            }
        )
        counts[kind] += 1
        if all(count >= examples_per_kind for count in counts.values()):
            break

    if not selected:
        raise RuntimeError(f"No test examples found for Grad-CAM model {model_name}")

    figure, axes = plt.subplots(len(selected), 3, figsize=(10, 3.2 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, example in enumerate(selected):
        original = example["image"].mean(dim=0).numpy()
        heatmap = example["heatmap"].numpy()
        true_label = int(example["true_label"])
        predicted_label = int(example["predicted_label"])
        axes[row, 0].imshow(original, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row, 0].set_title(f"Original: {Path(example['path']).name}")
        axes[row, 1].imshow(heatmap, cmap="jet", vmin=0.0, vmax=1.0)
        axes[row, 1].set_title("Grad-CAM heatmap")
        axes[row, 2].imshow(original, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row, 2].imshow(heatmap, cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
        axes[row, 2].set_title(
            f"{example['kind']}: true={CLASS_NAMES[true_label]}, "
            f"pred={CLASS_NAMES[predicted_label]}"
        )
        for axis in axes[row]:
            axis.axis("off")

    figure.suptitle(f"{model_name.title()} Grad-CAM (test split)", y=1.0)
    figure.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM examples for both models.")
    parser.add_argument("--config", type=Path, default=Path("configs/development.yaml"))
    parser.add_argument("--models", nargs="+", choices=("baseline", "attention"), default=["baseline", "attention"])
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/explainability"))
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--examples-per-kind", type=int, default=3)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.examples_per_kind < 1:
        raise ValueError("--examples-per-kind must be at least one")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    split_file = args.split or Path(config["data"].get("split_file", "data/splits/elpv.json"))
    split = json.loads(split_file.read_text(encoding="utf-8"))
    dataset = build_solar_dataset(
        config["data"].get("dataset", "ELPV"),
        config["data"],
        split_indices=split["test"],
        transform=build_eval_transform(config["data"]["image_size"]),
        validate_images=False,
    )
    checkpoint_root = args.checkpoint_dir or Path(config["project"]["checkpoint_dir"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_counts: dict[str, dict[str, int]] = {}

    for model_name in args.models:
        checkpoint_path = checkpoint_root / model_name / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing {model_name} checkpoint: {checkpoint_path}")
        model = _build_model(model_name, config)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device)
        output_file = args.output_dir / f"{model_name}_gradcam.png"
        all_counts[model_name] = generate_gradcam_figure(
            model_name,
            model,
            dataset,
            device,
            output_file,
            examples_per_kind=args.examples_per_kind,
        )
        print(f"{model_name}: Grad-CAM saved to {output_file}; examples={all_counts[model_name]}")

    (args.output_dir / "example_counts.json").write_text(
        json.dumps(all_counts, indent=2),
        encoding="utf-8",
    )
    print(
        "Grad-CAM highlights influential image regions; it does not establish "
        "causal correctness or fully explain a prediction."
    )


if __name__ == "__main__":
    main()
