from pathlib import Path

import yaml

from utils.data_loader import resolve_num_workers


ROOT = Path(__file__).resolve().parents[1]


def test_required_directories_exist() -> None:
    for directory in (
        "configs",
        "data",
        "data/raw",
        "data/processed",
        "data/splits",
        "models",
        "datasets",
        "training",
        "evaluation",
        "utils",
        "checkpoints",
        "results",
        "notebooks",
        "tests",
    ):
        assert (ROOT / directory).is_dir()


def test_development_config_is_valid() -> None:
    with (ROOT / "configs" / "development.yaml").open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    assert config["training"]["epochs"] == 8
    assert config["training"]["batch_size"] == 8
    assert config["data"]["dataset"] == "ELPV"
    assert config["model"]["attention_filters"] == 32


def test_windows_defaults_to_single_process_loading() -> None:
    assert resolve_num_workers(2, platform_name="nt") == 0
    assert resolve_num_workers(2, override=1, platform_name="nt") == 1


def test_worker_count_must_not_be_negative() -> None:
    import pytest

    with pytest.raises(ValueError):
        resolve_num_workers(2, override=-1)

