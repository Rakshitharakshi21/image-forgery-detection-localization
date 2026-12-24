"""Tests verifying authoritative size_bin assignments across full and test splits."""

from collections import Counter

import pytest

from src.data.dataset import ForgeryDataset
from src.data.paths import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config("configs/data.yaml")


@pytest.fixture(scope="module")
def full_dataset(config: dict) -> ForgeryDataset:
    return ForgeryDataset(config["split_file"], config, split=None)


@pytest.fixture(scope="module")
def test_dataset(config: dict) -> ForgeryDataset:
    return ForgeryDataset(config["split_file"], config, split="test")


def test_authentic_rows_are_na(full_dataset: ForgeryDataset) -> None:
    au_bins = [
        sb for lbl, sb in zip(full_dataset.labels, full_dataset.size_bins) if lbl == 0
    ]
    assert len(au_bins) == 7491
    assert all(sb == "na" for sb in au_bins)


def test_tampered_rows_are_valid_size_bins(full_dataset: ForgeryDataset) -> None:
    tp_bins = [
        sb for lbl, sb in zip(full_dataset.labels, full_dataset.size_bins) if lbl == 1
    ]
    assert len(tp_bins) == 5123
    assert set(tp_bins).issubset({"small", "medium", "large"})


def test_full_dataset_bin_counts(full_dataset: ForgeryDataset) -> None:
    counts = Counter(full_dataset.size_bins)
    assert counts["na"] == 7491
    assert counts["small"] == 1120
    assert counts["medium"] == 2803
    assert counts["large"] == 1200
    assert counts["small"] + counts["medium"] + counts["large"] == 5123


def test_no_missing_or_empty_size_bins(full_dataset: ForgeryDataset) -> None:
    assert len(full_dataset.size_bins) == 12614
    assert all(isinstance(sb, str) and sb.strip() != "" for sb in full_dataset.size_bins)


def test_test_split_bin_counts(test_dataset: ForgeryDataset) -> None:
    counts = Counter(test_dataset.size_bins)
    assert counts["na"] == 1124
    assert counts["small"] == 168
    assert counts["medium"] == 420
    assert counts["large"] == 180
    assert sum(counts.values()) == 1892
