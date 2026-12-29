from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
import xml.etree.ElementTree as ET

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


@dataclass(frozen=True)
class PVELADRecord:
    image_path: Path
    binary_label: int
    defect_types: tuple[str, ...]


class PVELADDataset(Dataset):
    """Supervised PVEL-AD subset using its annotated trainval and good images.

    The unannotated test images and ``othertypes/meterial`` folder are excluded:
    the former have no class labels in this download, and the latter has no
    documented binary label semantics.
    """

    def __init__(
        self,
        root: str | Path,
        transform: Optional[Callable] = None,
        validate_images: bool = False,
    ) -> None:
        self.root = Path(root)
        self.transform = transform
        self.records = self._load_records(validate_images)

    def _load_records(self, validate_images: bool) -> list[PVELADRecord]:
        annotations_dir = self.root / "trainval" / "Annotations"
        images_dir = self.root / "trainval" / "JPEGImages"
        good_dir = self.root / "othertypes" / "good"
        classes_file = self.root / "annotation_classes.txt"
        for path in (annotations_dir, images_dir, good_dir, classes_file):
            if not path.exists():
                raise FileNotFoundError(f"Missing PVEL-AD data path: {path}")

        known_classes = {
            line.strip()
            for line in classes_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        records: list[PVELADRecord] = []

        annotation_paths = sorted(annotations_dir.glob("*.xml"))
        if not annotation_paths:
            raise ValueError(f"No PVEL-AD annotations found in {annotations_dir}")
        annotated_stems = set()
        for annotation_path in annotation_paths:
            root = ET.parse(annotation_path).getroot()
            filename = root.findtext("filename")
            image_path = images_dir / (filename or f"{annotation_path.stem}.jpg")
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image referenced by annotation is missing: {image_path}"
                )

            defect_types: set[str] = set()
            for object_node in root.findall("object"):
                name = (object_node.findtext("name") or "").strip()
                if name not in known_classes:
                    raise ValueError(
                        f"Unknown PVEL-AD defect class {name!r} in {annotation_path}"
                    )
                defect_types.add(name)

            if validate_images:
                self._validate_image(image_path)
            label = 0 if defect_types else 1
            records.append(
                PVELADRecord(
                    image_path=image_path,
                    binary_label=label,
                    defect_types=tuple(sorted(defect_types)),
                )
            )
            annotated_stems.add(image_path.stem)

        for image_path in sorted(images_dir.glob("*.jpg")):
            if image_path.stem not in annotated_stems:
                raise FileNotFoundError(
                    f"PVEL-AD trainval image has no XML annotation: {image_path}"
                )

        good_images = sorted(good_dir.glob("*.jpg"))
        if not good_images:
            raise ValueError(f"No PVEL-AD good images found in {good_dir}")
        for image_path in good_images:
            if validate_images:
                self._validate_image(image_path)
            records.append(
                PVELADRecord(
                    image_path=image_path,
                    binary_label=1,
                    defect_types=(),
                )
            )

        if not records:
            raise ValueError(f"No labeled PVEL-AD images found under {self.root}")
        return records

    @staticmethod
    def _validate_image(image_path: Path) -> None:
        try:
            with Image.open(image_path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Corrupted PVEL-AD image: {image_path}") from error

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        try:
            with Image.open(record.image_path) as image:
                image = image.convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Unable to read PVEL-AD image: {record.image_path}") from error

        if self.transform is not None:
            image = self.transform(image)
        return image, record.binary_label, str(record.image_path)
