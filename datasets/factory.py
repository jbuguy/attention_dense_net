from collections.abc import Iterable
from pathlib import Path

from torch.utils.data import ConcatDataset, Dataset, Subset

from datasets.dataset import ELPVDataset
from datasets.pvelad import PVELADDataset


def build_solar_dataset(
    dataset_name: str,
    data_config: dict,
    transform=None,
    split_indices: list[int] | None = None,
    validate_images: bool = False,
) -> Dataset:
    elpv_root = Path(data_config.get("elpv_root", data_config.get("root", "data/raw/ELPV")))

    if dataset_name == "ELPV":
        dataset: Dataset = ELPVDataset(
            elpv_root,
            transform=transform,
            validate_images=validate_images,
        )
    elif dataset_name == "PVELAD":
        pvelad_root = Path(data_config["pvelad_root"])
        dataset = PVELADDataset(
            pvelad_root,
            transform=transform,
            validate_images=validate_images,
        )
    elif dataset_name == "COMBINED":
        pvelad_root = Path(data_config["pvelad_root"])
        dataset = ConcatDataset(
            [
                ELPVDataset(
                    elpv_root,
                    transform=transform,
                    validate_images=validate_images,
                ),
                PVELADDataset(
                    pvelad_root,
                    transform=transform,
                    validate_images=validate_images,
                ),
            ]
        )
    else:
        raise ValueError(
            f"Unsupported dataset {dataset_name!r}; expected ELPV, PVELAD, or COMBINED"
        )

    if split_indices is not None:
        return Subset(dataset, split_indices)
    return dataset


def get_binary_labels(dataset: Dataset) -> list[int]:
    if isinstance(dataset, Subset):
        labels = get_binary_labels(dataset.dataset)
        return [labels[index] for index in dataset.indices]
    if isinstance(dataset, ConcatDataset):
        return [
            label
            for component in dataset.datasets
            for label in get_binary_labels(component)
        ]
    records = getattr(dataset, "records", None)
    if records is None:
        raise TypeError(f"Cannot extract labels from dataset type {type(dataset).__name__}")
    return [int(record.binary_label) for record in records]


def undersample_training_indices(
    labels: Iterable[int],
    train_indices: list[int],
    max_class_difference: int,
    seed: int,
) -> tuple[list[int], list[int]]:
    import numpy as np

    if max_class_difference < 0:
        raise ValueError("max_class_difference cannot be negative")

    by_class: dict[int, list[int]] = {}
    label_values = list(labels)
    for index in train_indices:
        by_class.setdefault(int(label_values[index]), []).append(index)
    if len(by_class) != 2:
        raise ValueError("Binary undersampling requires exactly two classes")

    counts = {label: len(indices) for label, indices in by_class.items()}
    minority_label = min(counts, key=counts.get)
    majority_label = max(counts, key=counts.get)
    target_majority_count = min(
        counts[majority_label],
        counts[minority_label] + max_class_difference,
    )
    rng = np.random.default_rng(seed)
    kept_majority = set(
        rng.choice(
            by_class[majority_label],
            size=target_majority_count,
            replace=False,
        ).tolist()
    )
    kept = [
        index
        for index in train_indices
        if int(label_values[index]) != majority_label or index in kept_majority
    ]
    kept_indices = set(kept)
    discarded = [index for index in train_indices if index not in kept_indices]
    return kept, discarded
