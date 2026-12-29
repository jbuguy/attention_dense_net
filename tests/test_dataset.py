from pathlib import Path

import pytest

from datasets.dataset import ELPVDataset, probability_to_binary_label
from datasets.preprocessing import inspect_elpv_labels
from datasets.splits import create_stratified_split


ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ELPV"


def test_probability_binary_mapping() -> None:
    assert probability_to_binary_label(0.0) == 1
    assert probability_to_binary_label(0.3333333333333333) == 0
    assert probability_to_binary_label(0.6666666666666666) == 0
    assert probability_to_binary_label(1.0) == 0

    with pytest.raises(ValueError):
        probability_to_binary_label(-0.1)


def test_elpv_summary_counts() -> None:
    summary = inspect_elpv_labels(ROOT / "labels.csv")
    assert summary["total_images"] == 2624
    assert summary["defective"] == 1116
    assert summary["defect_free"] == 1508


def test_elpv_loader_reads_all_images() -> None:
    dataset = ELPVDataset(ROOT, validate_images=True)
    assert len(dataset) == 2624
    image, label, path = dataset[0]
    assert image.mode == "RGB"
    assert label in (0, 1)
    assert Path(path).is_file()


def test_stratified_split_has_no_overlap_and_preserves_labels() -> None:
    dataset = ELPVDataset(ROOT, validate_images=False)
    labels = [record.binary_label for record in dataset.records]
    train, val, test = create_stratified_split(labels, seed=42)

    assert len(train) == 2099
    assert len(val) == 262
    assert len(test) == 263
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)
    assert set(train) | set(val) | set(test) == set(range(2624))
