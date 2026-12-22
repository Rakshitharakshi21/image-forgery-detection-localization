"""Unit tests for the Day 2 dataset pipeline (configs, paths, transforms, dataset)."""

import ast
import inspect
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import src.data.dataset as dataset_module
import src.data.transforms as transforms_module
from src.data.dataset import ForgeryDataset
from src.data.paths import load_config, mask_path_for, resolve

SEED = 42
EXPECTED_TOTAL = 12614
EXPECTED_COUNTS = {"train": 8829, "val": 1893, "test": 1892}


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config("configs/data.yaml")


@pytest.fixture(scope="module")
def full_dataset(config: dict) -> ForgeryDataset:
    # Load the combined split_with_sizes.csv across all splits (split=None)
    return ForgeryDataset(config["split_file"], config, split=None)


def _sample_indices(indices: list[int], k: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return rng.sample(indices, min(k, len(indices)))


def test_shapes(full_dataset: ForgeryDataset, config: dict) -> None:
    size = int(config["image_size"])
    chosen = _sample_indices(list(range(len(full_dataset))), 20, SEED)
    assert len(chosen) == 20

    for idx in chosen:
        sample = full_dataset[idx]
        img = sample["image"]
        mask = sample["mask"]
        lbl = sample["label"]

        assert tuple(img.shape) == (3, size, size)
        assert tuple(mask.shape) == (1, size, size)
        assert img.dtype == torch.float32
        assert mask.dtype == torch.float32
        assert lbl.dtype == torch.int64
        assert lbl.ndim == 0

    print(f"\n[test_shapes] Checked {len(chosen)} random records: all shapes/dtypes match.")


def test_mask_binary(full_dataset: ForgeryDataset) -> None:
    tp_indices = [i for i, lbl in enumerate(full_dataset.labels) if lbl == 1]
    chosen = _sample_indices(tp_indices, 50, SEED + 1)
    assert len(chosen) == 50

    for idx in chosen:
        mask = full_dataset[idx]["mask"]
        uniq = set(torch.unique(mask).tolist())
        assert uniq.issubset({0.0, 1.0}), (
            f"Non-binary mask values {sorted(uniq)} for {full_dataset.paths[idx]}"
        )

    print(f"\n[test_mask_binary] Checked {len(chosen)} tampered masks: all strictly in {{0.0, 1.0}}.")


def test_authentic_mask_empty(full_dataset: ForgeryDataset, config: dict) -> None:
    au_indices = [i for i, lbl in enumerate(full_dataset.labels) if lbl == 0]
    chosen = _sample_indices(au_indices, 20, SEED + 2)
    assert len(chosen) == 20

    for idx in chosen:
        sample = full_dataset[idx]
        assert sample["label"].item() == 0
        assert sample["mask"].sum().item() == 0.0
        # Confirm no physical mask file is referenced or used for authentic images
        assert mask_path_for(sample["path"], config) is None

    print(f"\n[test_authentic_mask_empty] Checked {len(chosen)} authentic records: all masks are zero and in-memory.")


def test_tampered_mask_nonempty(full_dataset: ForgeryDataset) -> None:
    tp_indices = [i for i, lbl in enumerate(full_dataset.labels) if lbl == 1]
    chosen = _sample_indices(tp_indices, 50, SEED + 3)
    assert len(chosen) == 50

    empty_files: list[str] = []
    lt10_files: list[tuple[str, int]] = []

    for idx in chosen:
        sample = full_dataset[idx]
        forged_px = int(torch.count_nonzero(sample["mask"]).item())
        fname = Path(sample["path"]).name
        if forged_px == 0:
            empty_files.append(fname)
        elif forged_px < 10:
            lt10_files.append((fname, forged_px))

    print(f"\n[test_tampered_mask_nonempty] Checked {len(chosen)} tampered masks:")
    print(f"  Empty after resize:            {len(empty_files)}")
    if empty_files:
        print(f"    Files: {empty_files}")
    print(f"  Non-empty with < 10 forged px: {len(lt10_files)}")
    if lt10_files:
        print(f"    Files: {lt10_files}")

    # Direct 256x256 audit reported 0 empty masks across all 5,123 tampered images
    assert len(empty_files) == 0, f"Unexpected empty masks after resizing: {empty_files}"


def test_pairing(full_dataset: ForgeryDataset, config: dict) -> None:
    tp_indices = [i for i, lbl in enumerate(full_dataset.labels) if lbl == 1]
    chosen = _sample_indices(tp_indices, 10, SEED + 4)
    assert len(chosen) == 10

    for idx in chosen:
        raw_path = full_dataset.paths[idx]
        img_path = resolve(raw_path, config)
        msk_path = mask_path_for(img_path, config)

        assert msk_path is not None
        assert img_path.exists()
        assert msk_path.exists()

        # Open with PIL directly (no EXIF rotation) and verify raw dimensions match
        with Image.open(img_path) as im, Image.open(msk_path) as gm:
            assert im.size == gm.size, (
                f"Dimension mismatch: {img_path.name} {im.size} vs {msk_path.name} {gm.size}"
            )

    print(f"\n[test_pairing] Verified {len(chosen)} tampered image/mask pairs exist with matching raw dimensions.")


def test_no_exif_rotation() -> None:
    for mod in (dataset_module, transforms_module):
        src = inspect.getsource(mod)
        tree = ast.parse(src)

        bad_refs: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "exif_transpose":
                        bad_refs.append(f"import {alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "exif_transpose" in alias.name:
                        bad_refs.append(f"import {alias.name}")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "exif_transpose":
                    bad_refs.append("call .exif_transpose()")
                elif isinstance(func, ast.Name) and func.id == "exif_transpose":
                    bad_refs.append("call exif_transpose()")

        assert not bad_refs, f"{mod.__name__} uses EXIF rotation: {bad_refs}"

    print("\n[test_no_exif_rotation] Confirmed neither dataset.py nor transforms.py imports or calls exif_transpose.")


def test_split_coverage(config: dict) -> None:
    df = pd.read_csv(config["split_file"], keep_default_na=False)

    assert len(df) == EXPECTED_TOTAL, f"Expected {EXPECTED_TOTAL} rows, got {len(df)}"
    assert "split" in df.columns, "Combined CSV must contain a 'split' column."

    # Check missing/empty paths
    raw_paths = df["path"].astype(str).str.strip()
    assert int((raw_paths == "").sum()) == 0, "Found empty image paths."

    # Normalize paths for duplicate/multi-split checks
    norm_paths = raw_paths.apply(lambda p: str(Path(p.replace("\\", "/")).resolve()).lower())
    assert int(norm_paths.duplicated().sum()) == 0, "Found duplicate image paths in split CSV."

    # Check split validity and exact counts
    splits = df["split"].astype(str).str.strip().str.lower()
    valid_set = set(EXPECTED_COUNTS.keys())
    invalid = sorted(set(splits.unique()) - valid_set)
    assert not invalid, f"Found invalid split assignments: {invalid}"

    # Verify every image appears in exactly one split (already implied by 0 duplicates + valid split)
    split_per_path = pd.DataFrame({"norm": norm_paths, "split": splits}).groupby("norm")["split"].nunique()
    assert int((split_per_path != 1).sum()) == 0, "Some images appear in multiple splits."

    counts = splits.value_counts().to_dict()
    for split_name, expected in EXPECTED_COUNTS.items():
        actual = int(counts.get(split_name, 0))
        assert actual == expected, f"Split '{split_name}': expected {expected}, got {actual}"

    print(
        f"\n[test_split_coverage] total={len(df)}, "
        f"train={counts['train']}, val={counts['val']}, test={counts['test']}, "
        f"duplicates=0, missing=0, multi_split=0."
    )
