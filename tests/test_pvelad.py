from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image
import pytest

from datasets.factory import (
    build_solar_dataset,
    get_binary_labels,
    undersample_training_indices,
)
from datasets.pvelad import PVELADDataset


def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color="white").save(path)


def _create_pvelad(root: Path) -> None:
    annotations = root / "trainval" / "Annotations"
    images = root / "trainval" / "JPEGImages"
    good = root / "othertypes" / "good"
    annotations.mkdir(parents=True)
    images.mkdir(parents=True)
    good.mkdir(parents=True)
    (root / "annotation_classes.txt").write_text("crack\nblack_core\n", encoding="utf-8")

    for filename, defect in (("bad.jpg", "crack"), ("empty.jpg", None)):
        _write_image(images / filename)
        annotation = ET.Element("annotation")
        ET.SubElement(annotation, "filename").text = filename
        if defect:
            object_node = ET.SubElement(annotation, "object")
            ET.SubElement(object_node, "name").text = defect
        ET.ElementTree(annotation).write(
            annotations / f"{Path(filename).stem}.xml",
            encoding="utf-8",
        )
    _write_image(good / "good.jpg")


def test_pvelad_uses_annotation_and_good_folder_labels(tmp_path: Path) -> None:
    _create_pvelad(tmp_path)
    dataset = PVELADDataset(tmp_path, validate_images=True)

    assert [record.binary_label for record in dataset.records] == [0, 1, 1]
    bad_index = next(
        index
        for index, record in enumerate(dataset.records)
        if record.image_path.name == "bad.jpg"
    )
    image, label, path = dataset[bad_index]
    assert image.mode == "RGB"
    assert label == 0
    assert Path(path).name == "bad.jpg"


def test_combined_dataset_and_subset_preserve_labels(tmp_path: Path) -> None:
    elpv_root = tmp_path / "ELPV"
    elpv_root.mkdir()
    _write_image(elpv_root / "clean.png")
    _write_image(elpv_root / "defect.png")
    (elpv_root / "labels.csv").write_text(
        "clean.png 0.0 mono\ndefect.png 0.5 mono\n",
        encoding="utf-8",
    )
    pvelad_root = tmp_path / "PVELAD"
    _create_pvelad(pvelad_root)

    dataset = build_solar_dataset(
        "COMBINED",
        {"root": str(elpv_root), "pvelad_root": str(pvelad_root)},
    )
    subset = build_solar_dataset(
        "COMBINED",
        {"root": str(elpv_root), "pvelad_root": str(pvelad_root)},
        split_indices=[3, 0],
    )

    assert get_binary_labels(dataset) == [1, 0, 0, 1, 1]
    assert get_binary_labels(subset) == [1, 1]


def test_training_undersampling_caps_majority_difference() -> None:
    labels = [0] * 10 + [1] * 20
    train_indices = list(range(len(labels)))

    kept, discarded = undersample_training_indices(
        labels,
        train_indices,
        max_class_difference=2,
        seed=7,
    )

    kept_counts = {label: sum(labels[index] == label for index in kept) for label in (0, 1)}
    assert abs(kept_counts[0] - kept_counts[1]) == 2
    assert set(kept).isdisjoint(discarded)
    assert set(kept) | set(discarded) == set(train_indices)


def test_pvelad_rejects_unknown_defect_class(tmp_path: Path) -> None:
    _create_pvelad(tmp_path)
    annotation = tmp_path / "trainval" / "Annotations" / "bad.xml"
    root = ET.parse(annotation).getroot()
    root.find("object").find("name").text = "unknown"
    ET.ElementTree(root).write(annotation, encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown PVEL-AD defect class"):
        PVELADDataset(tmp_path)
