import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF
from tqdm import tqdm

from datasets.factory import build_solar_dataset
from datasets.transforms import build_eval_transform
from evaluation.evaluate import _build_model, calculate_test_metrics
from utils.data_loader import resolve_num_workers


def _stable_seed(seed: int, path: str, corruption: str, severity: float) -> int:
    value = f"{seed}:{path}:{corruption}:{severity:.8g}".encode("utf-8")
    digest = hashlib.sha256(value).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def corrupt_batch(
    normalized_images: torch.Tensor,
    paths: list[str],
    corruption: str,
    severity: float,
    seed: int = 42,
) -> torch.Tensor:
    """Apply deterministic evaluation-only corruption in RGB [0, 1] space."""
    if normalized_images.ndim != 4 or normalized_images.shape[1] != 3:
        raise ValueError("Expected normalized images with shape Bx3xHxW")
    if len(paths) != normalized_images.shape[0]:
        raise ValueError("One path is required for every image in the batch")
    if severity < 0:
        raise ValueError("Corruption severity must be non-negative")
    if corruption not in {"gaussian_noise", "gaussian_blur", "brightness", "contrast"}:
        raise ValueError(f"Unknown corruption type: {corruption}")

    device = normalized_images.device
    mean = normalized_images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = normalized_images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    images = (normalized_images * std + mean).clamp(0.0, 1.0)
    corrupted: list[torch.Tensor] = []

    for image, path in zip(images, paths):
        if corruption == "gaussian_noise" and severity > 0:
            generator = torch.Generator(device=device)
            generator.manual_seed(_stable_seed(seed, path, corruption, severity))
            noise = torch.randn(
                (1, image.shape[1], image.shape[2]),
                generator=generator,
                device=device,
                dtype=image.dtype,
            )
            image = (image + noise * severity).clamp(0.0, 1.0)
        elif corruption == "gaussian_blur" and severity > 0:
            image = TF.gaussian_blur(image, kernel_size=[7, 7], sigma=severity)
        elif corruption == "brightness":
            image = TF.adjust_brightness(image, brightness_factor=severity)
        elif corruption == "contrast":
            image = TF.adjust_contrast(image, contrast_factor=severity)
        corrupted.append(image)

    return (torch.stack(corrupted) - mean) / std


@torch.no_grad()
def evaluate_corruption(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    corruption: str,
    severity: float,
    seed: int,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []

    for images, targets, paths in tqdm(
        loader,
        desc=f"{corruption}={severity:g}",
        leave=False,
    ):
        images = images.to(device, non_blocking=True)
        images = corrupt_batch(images, paths, corruption, severity, seed)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Non-finite {corruption} logits at severity {severity}"
            )
        probabilities.extend(torch.sigmoid(logits).squeeze(1).float().cpu().tolist())
        labels.extend(targets.numpy().tolist())

    metrics, _, _ = calculate_test_metrics(
        pd.Series(labels).to_numpy(),
        pd.Series(probabilities).to_numpy(),
    )
    return metrics


def _sweep_specs(config: dict) -> list[tuple[str, float, str, float]]:
    robustness = config["robustness"]
    specs: list[tuple[str, float, str, float]] = []
    specs.extend(
        ("gaussian_noise", float(sigma), "standard", float(sigma))
        for sigma in robustness["gaussian_noise_sigmas"]
    )
    specs.extend(
        ("gaussian_blur", float(sigma), "standard", float(sigma))
        for sigma in robustness["gaussian_blur_sigmas"]
    )
    for delta in robustness["brightness_deltas"]:
        delta = float(delta)
        specs.append(("brightness", delta, "darken", max(0.0, 1.0 - delta)))
        if delta > 0:
            specs.append(("brightness", delta, "brighten", 1.0 + delta))
    for delta in robustness["contrast_deltas"]:
        delta = float(delta)
        specs.append(("contrast", delta, "lower", max(0.0, 1.0 - delta)))
        if delta > 0:
            specs.append(("contrast", delta, "higher", 1.0 + delta))
    return specs


def _plot_robustness(results: pd.DataFrame, output_dir: Path) -> None:
    for corruption in results["corruption"].unique():
        subset = results[results["corruption"] == corruption]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for model_name in subset["model"].unique():
            model_subset = subset[subset["model"] == model_name]
            for variant in model_subset["variant"].unique():
                curve = model_subset[model_subset["variant"] == variant].sort_values("severity")
                label = model_name if variant == "standard" else f"{model_name} ({variant})"
                axes[0].plot(curve["severity"], curve["macro_f1"], marker="o", label=label)
                axes[1].plot(curve["severity"], curve["roc_auc"], marker="o", label=label)

        axes[0].set(title=f"{corruption}: Macro F1", xlabel="Severity", ylabel="Macro F1")
        axes[1].set(title=f"{corruption}: ROC-AUC", xlabel="Severity", ylabel="ROC-AUC")
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{corruption}_robustness.png", dpi=160)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate robustness to image corruptions.")
    parser.add_argument("--config", type=Path, default=Path("configs/development.yaml"))
    parser.add_argument("--models", nargs="+", choices=("baseline", "attention"), default=["baseline", "attention"])
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/robustness"))
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(config["training"]["mixed_precision"] and device.type == "cuda")
    split_file = args.split or Path(config["data"].get("split_file", "data/splits/elpv.json"))
    split = json.loads(split_file.read_text(encoding="utf-8"))
    dataset = build_solar_dataset(
        config["data"].get("dataset", "ELPV"),
        config["data"],
        split_indices=split["test"],
        transform=build_eval_transform(config["data"]["image_size"]),
        validate_images=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=resolve_num_workers(config["data"]["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    checkpoint_root = args.checkpoint_dir or Path(config["project"]["checkpoint_dir"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_rows: list[dict[str, object]] = []

    for model_name in args.models:
        checkpoint_path = checkpoint_root / model_name / "best.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing {model_name} checkpoint: {checkpoint_path}")
        model = _build_model(model_name, config)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device).eval()

        for corruption, severity, variant, applied_severity in _sweep_specs(config):
            metrics = evaluate_corruption(
                model,
                loader,
                device,
                corruption,
                applied_severity,
                seed=config["project"]["seed"],
                use_amp=use_amp,
            )
            result_rows.append(
                {
                    "model": model_name,
                    "corruption": corruption,
                    "severity": severity,
                    "variant": variant,
                    "applied_severity": applied_severity,
                    **metrics,
                }
            )

    results = pd.DataFrame(result_rows)
    results.to_csv(args.output_dir / "robustness_results.csv", index=False)
    (args.output_dir / "robustness_results.json").write_text(
        results.to_json(orient="records", indent=2),
        encoding="utf-8",
    )
    _plot_robustness(results, args.output_dir)
    print(f"Saved robustness results to {args.output_dir}")


if __name__ == "__main__":
    main()
