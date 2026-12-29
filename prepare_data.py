import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from torch.utils.data import DataLoader

from datasets.factory import build_solar_dataset, get_binary_labels, undersample_training_indices
from datasets.preprocessing import inspect_elpv_labels
from datasets.splits import create_stratified_split, save_split
from datasets.transforms import build_eval_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare solar-cell dataset splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/development.yaml"))
    parser.add_argument("--dataset", choices=("ELPV", "PVELAD", "COMBINED"), default=None)
    parser.add_argument("--root", type=Path, default=None, help="Override the ELPV data root.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--sample-grid", type=Path, default=None)
    parser.add_argument("--validate-images", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_config = dict(config["data"])
    dataset_name = args.dataset or data_config.get("dataset", "ELPV")
    seed = args.seed if args.seed is not None else config["project"]["seed"]
    if args.root is not None:
        data_config["root"] = str(args.root)

    dataset = build_solar_dataset(
        dataset_name,
        data_config,
        validate_images=args.validate_images or dataset_name == "ELPV",
    )
    labels = get_binary_labels(dataset)
    if dataset_name == "ELPV":
        labels_file = Path(data_config.get("root", "data/raw/ELPV")) / data_config.get(
            "labels_file", "labels.csv"
        )
        if labels_file.is_file():
            summary = inspect_elpv_labels(labels_file)
            print("ELPV source summary:")
            print(
                json.dumps(
                    {
                        key: dict(value) if isinstance(value, Counter) else value
                        for key, value in summary.items()
                    },
                    indent=2,
                )
            )

    train_indices, val_indices, test_indices = create_stratified_split(
        labels,
        seed=seed,
        train_fraction=data_config.get("train_fraction", 0.80),
        val_fraction=data_config.get("val_fraction", 0.10),
    )
    excluded_train_indices: list[int] = []
    if data_config.get("undersample", False):
        train_indices, excluded_train_indices = undersample_training_indices(
            labels,
            train_indices,
            max_class_difference=data_config.get("max_class_difference", 450),
            seed=seed,
        )

    configured_split = data_config.get("split_file")
    split_file = args.output or (
        Path(configured_split)
        if dataset_name == data_config.get("dataset", "ELPV") and configured_split
        else Path("data/splits") / f"{dataset_name.lower()}.json"
    )
    save_split(
        split_file,
        train_indices,
        val_indices,
        test_indices,
        excluded_train_indices=excluded_train_indices,
    )

    print(f"Dataset: {dataset_name}")
    print(f"Available labeled images: {len(labels)}")
    print(f"Class mapping: defective=0, defect-free=1")
    print(f"Saved split: {split_file}")
    for name, indices in (
        ("train", train_indices),
        ("validation", val_indices),
        ("test", test_indices),
        ("excluded from train by undersampling", excluded_train_indices),
    ):
        if not indices and name.startswith("excluded"):
            continue
        counts = Counter(labels[index] for index in indices)
        print(
            f"{name}: {len(indices)} images "
            f"(defective={counts.get(0, 0)}, defect-free={counts.get(1, 0)})"
        )

    sample_indices = train_indices[:16]
    sample_dataset = build_solar_dataset(
        dataset_name,
        data_config,
        split_indices=sample_indices,
        transform=build_eval_transform(data_config["image_size"]),
    )
    sample_loader = DataLoader(sample_dataset, batch_size=16, shuffle=False)
    images, labels_batch, paths = next(iter(sample_loader))
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for axis, tensor, label, path in zip(axes.flat, images, labels_batch.tolist(), paths):
        mean = tensor.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = tensor.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        display_image = (tensor * std + mean).clamp(0.0, 1.0)
        axis.imshow(display_image.permute(1, 2, 0))
        axis.set_title(f"{label}: {Path(path).name}")
        axis.axis("off")

    sample_grid = args.sample_grid or Path("results") / f"{dataset_name.lower()}_samples.png"
    sample_grid.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(sample_grid, dpi=150)
    plt.close(fig)
    print(f"Saved sample grid: {sample_grid}")


if __name__ == "__main__":
    main()
