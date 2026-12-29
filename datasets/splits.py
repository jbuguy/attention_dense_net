import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import train_test_split


def create_stratified_split(
    labels: Iterable[int],
    seed: int = 42,
    train_fraction: float = 0.80,
    val_fraction: float = 0.10,
) -> tuple[list[int], list[int], list[int]]:
    labels_array = np.asarray(list(labels), dtype=np.int64)
    indices = np.arange(len(labels_array))

    train_indices, remaining_indices, train_labels, remaining_labels = train_test_split(
        indices,
        labels_array,
        train_size=train_fraction,
        random_state=seed,
        stratify=labels_array,
    )

    remaining_fraction = val_fraction / (1.0 - train_fraction)
    val_indices, test_indices = train_test_split(
        remaining_indices,
        train_size=remaining_fraction,
        random_state=seed,
        stratify=remaining_labels,
    )
    return train_indices.tolist(), val_indices.tolist(), test_indices.tolist()


def save_split(
    output_file: str | Path,
    train_indices: list[int],
    val_indices: list[int],
    test_indices: list[int],
    excluded_train_indices: list[int] | None = None,
) -> None:
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    split = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
    }
    if excluded_train_indices is not None:
        split["excluded_train"] = excluded_train_indices
    output_file.write_text(
        json.dumps(split, indent=2),
        encoding="utf-8",
    )
