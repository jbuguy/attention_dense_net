import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.factory import build_solar_dataset
from datasets.transforms import build_eval_transform
from models.attention_densenet import build_attention_densenet169
from models.densenet import build_densenet169, count_parameters
from utils.data_loader import resolve_num_workers


CLASS_NAMES = ["Defective (0)", "Defect-free (1)"]


def calculate_test_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, dict[str, dict[str, float]]]:
    predictions = (probabilities >= 0.5).astype(np.int64)
    if not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities contain NaN or infinity")
    if len(np.unique(labels)) < 2:
        raise ValueError("ROC-AUC requires both classes in the test split")

    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return metrics, matrix, report


def _build_model(model_name: str, config: dict) -> torch.nn.Module:
    model_config = config["model"]
    if model_name == "baseline":
        return build_densenet169(
            pretrained=False,
            dropout=model_config["dropout"],
            binary_output=model_config["binary_output"],
        )
    if model_name == "attention":
        return build_attention_densenet169(
            pretrained=False,
            attention_channels=model_config["attention_filters"],
            hidden_size=model_config["attention_hidden_size"],
            dropout=model_config["dropout"],
        )
    raise ValueError(f"Unknown model: {model_name}")


@torch.no_grad()
def evaluate_checkpoint(
    model_name: str,
    checkpoint_path: Path,
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, list[str], dict]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing {model_name} checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()

    labels: list[int] = []
    probabilities: list[float] = []
    paths: list[str] = []
    inference_seconds = 0.0
    inference_images = 0
    evaluated_images = 0
    warmup_batches = min(3, max(0, len(loader) - 1))

    for batch_index, (images, targets, batch_paths) in enumerate(
        tqdm(loader, desc=f"Evaluate {model_name}")
    ):
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if batch_index >= warmup_batches:
            inference_seconds += time.perf_counter() - started
            inference_images += len(batch_paths)

        if logits.shape != (targets.shape[0], 1):
            raise AssertionError(
                f"{model_name} expected logits shape {(targets.shape[0], 1)}, "
                f"got {tuple(logits.shape)}"
            )
        if not torch.isfinite(logits).all():
            invalid_paths = [
                path
                for path, is_finite in zip(
                    batch_paths,
                    torch.isfinite(logits).squeeze(1).cpu().tolist(),
                )
                if not is_finite
            ]
            raise FloatingPointError(
                f"{model_name} produced non-finite logits for: {invalid_paths[:5]}"
            )

        batch_probabilities = torch.sigmoid(logits).squeeze(1).float().cpu().numpy()
        probabilities.extend(batch_probabilities.tolist())
        labels.extend(targets.numpy().astype(np.int64).tolist())
        paths.extend(batch_paths)
        evaluated_images += len(batch_paths)

    labels_array = np.asarray(labels, dtype=np.int64)
    probabilities_array = np.asarray(probabilities, dtype=np.float64)
    metrics, matrix, report = calculate_test_metrics(labels_array, probabilities_array)
    metrics["inference_ms_per_image"] = inference_seconds * 1000.0 / inference_images
    metrics["inference_warmup_batches"] = warmup_batches
    metrics["checkpoint_epoch"] = int(checkpoint["epoch"])
    model_parameters, _ = count_parameters(model)
    metrics["parameter_count"] = int(model_parameters)

    return metrics, matrix, labels_array, probabilities_array, paths, report


def _plot_training_curves(histories: dict[str, Path], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, history_path in histories.items():
        if not history_path.is_file():
            raise FileNotFoundError(f"Missing training history: {history_path}")
        history = pd.read_csv(history_path)
        axes[0].plot(history["epoch"], history["train_loss"], label=f"{name} train")
        axes[0].plot(history["epoch"], history["val_loss"], linestyle="--", label=f"{name} val")
        axes[1].plot(history["epoch"], history["accuracy"], label=name)

    axes[0].set(title="Training and validation loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def _plot_roc(
    labels: np.ndarray,
    probabilities_by_model: dict[str, np.ndarray],
    output_file: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(6, 6))
    for model_name, probabilities in probabilities_by_model.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
        auc = roc_auc_score(labels, probabilities)
        axis.plot(false_positive_rate, true_positive_rate, label=f"{model_name} (AUC={auc:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC curves (positive class: defect-free)",
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def _plot_confusion_matrix(matrix: np.ndarray, model_name: str, output_file: Path) -> None:
    fig, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=axis,
    )
    axis.set(xlabel="Predicted label", ylabel="True label", title=f"{model_name} confusion matrix")
    fig.tight_layout()
    fig.savefig(output_file, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DenseNet models on a shared test split.")
    parser.add_argument("--config", type=Path, default=Path("configs/development.yaml"))
    parser.add_argument("--models", nargs="+", choices=("baseline", "attention"), default=["baseline", "attention"])
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation"))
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
    test_dataset = build_solar_dataset(
        config["data"].get("dataset", "ELPV"),
        config["data"],
        split_indices=split["test"],
        transform=build_eval_transform(config["data"]["image_size"]),
        validate_images=False,
    )
    workers = resolve_num_workers(config["data"]["num_workers"])
    loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    checkpoint_root = args.checkpoint_dir or Path(config["project"]["checkpoint_dir"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, dict[str, float]] = {}
    probabilities_by_model: dict[str, np.ndarray] = {}
    labels_for_roc: np.ndarray | None = None

    for model_name in args.models:
        model = _build_model(model_name, config)
        metrics, matrix, labels, probabilities, paths, report = evaluate_checkpoint(
            model_name=model_name,
            checkpoint_path=checkpoint_root / model_name / "best.pt",
            model=model,
            loader=loader,
            device=device,
            use_amp=use_amp,
        )
        if labels_for_roc is not None and not np.array_equal(labels_for_roc, labels):
            raise RuntimeError(f"{model_name} evaluation labels differ from the shared test split")
        labels_for_roc = labels
        all_results[model_name] = metrics
        probabilities_by_model[model_name] = probabilities

        model_output = args.output_dir / model_name
        model_output.mkdir(parents=True, exist_ok=True)
        (model_output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (model_output / "classification_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )
        _plot_confusion_matrix(matrix, model_name, model_output / "confusion_matrix.png")

        predictions = (probabilities >= 0.5).astype(np.int64)
        pd.DataFrame(
            {
                "image_path": paths,
                "label": labels,
                "probability_defect_free": probabilities,
                "prediction": predictions,
            }
        ).to_csv(model_output / "predictions.csv", index=False)
        print(f"{model_name}: {json.dumps(metrics, indent=2)}")

    if len(args.models) == 2:
        if labels_for_roc is None:
            raise RuntimeError("No test labels were loaded")
        _plot_roc(labels_for_roc, probabilities_by_model, args.output_dir / "roc_curves.png")
        histories = {
            model_name: Path(config["project"]["output_dir"]) / model_name / "history.csv"
            for model_name in args.models
        }
        _plot_training_curves(histories, args.output_dir)

    comparison = pd.DataFrame.from_dict(all_results, orient="index")
    comparison.index.name = "model"
    comparison.to_csv(args.output_dir / "model_comparison.csv")
    (args.output_dir / "model_comparison.json").write_text(
        json.dumps(all_results, indent=2),
        encoding="utf-8",
    )
    print(f"Saved evaluation outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
