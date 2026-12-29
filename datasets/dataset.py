from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ELPVRecord:
    image_path: Path
    defect_probability: float
    binary_label: int
    module_type: str


def probability_to_binary_label(probability: float) -> int:
    """Convert ELPV's defect probability to paper-style binary labels.

    0.0 means defect-free and positive values indicate defects of increasing
    severity. Thus the paper's defective=0, defect-free=1 convention is:
    probability > 0.0 -> 0, probability == 0.0 -> 1.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"ELPV probability must be in [0, 1], got {probability}")
    return 0 if probability > 0.0 else 1


class ELPVDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split_indices: Optional[list[int]] = None,
        transform: Optional[Callable] = None,
        validate_images: bool = True,
    ) -> None:
        self.root = Path(root)
        self.labels_file = self.root / "labels.csv"
        self.transform = transform
        self.records = self._load_records(validate_images)

        if split_indices is not None:
            indices = set(split_indices)
            self.records = [record for index, record in enumerate(self.records) if index in indices]

    def _load_records(self, validate_images: bool) -> list[ELPVRecord]:
        if not self.labels_file.is_file():
            raise FileNotFoundError(f"Missing ELPV labels CSV: {self.labels_file}")

        frame = pd.read_csv(
            self.labels_file,
            sep=r"\s+",
            header=None,
            names=["image_path", "defect_probability", "module_type"],
            dtype={"image_path": str, "module_type": str},
        )

        records: list[ELPVRecord] = []
        for row in frame.itertuples(index=False):
            probability = float(row.defect_probability)
            image_path = self.root / str(row.image_path)
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing ELPV image: {image_path}")

            if validate_images:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except (UnidentifiedImageError, OSError) as error:
                    raise ValueError(f"Corrupted ELPV image: {image_path}") from error

            records.append(
                ELPVRecord(
                    image_path=image_path,
                    defect_probability=probability,
                    binary_label=probability_to_binary_label(probability),
                    module_type=row.module_type,
                )
            )

        if not records:
            raise ValueError(f"No ELPV records found in {self.labels_file}")
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        try:
            with Image.open(record.image_path) as image:
                image = image.convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Unable to read ELPV image: {record.image_path}") from error

        if self.transform is not None:
            image = self.transform(image)

        return image, record.binary_label, str(record.image_path)
