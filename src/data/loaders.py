"""Train, validation, and test DataLoader builders with reproducible seeding.

Uses the existing ForgeryDataset without duplicating loading logic or modifying
split assignments.
"""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import ForgeryDataset
from src.data.paths import PROJECT_ROOT, load_config

EXPECTED_SPLITS = ("train", "val", "test")
EXPECTED_TOTAL_RECORDS = 12614


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy RNGs inside each DataLoader worker reproducibly."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _resolve_repo_path(path_value: str | Path) -> Path:
    """Resolve a relative config path against cwd or project root."""
    p = Path(path_value)
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    return p


def _resolve_split_sources(config: dict[str, Any]) -> tuple[str, dict[str, Path]]:
    """Choose separate train/val/test CSVs if all three exist, else split_file."""
    splits_dir = _resolve_repo_path(config["splits_dir"])
    separate = {name: splits_dir / f"{name}.csv" for name in EXPECTED_SPLITS}
    if all(p.exists() for p in separate.values()):
        return "separate_csvs", separate

    split_file = _resolve_repo_path(config["split_file"])
    if not split_file.exists():
        raise FileNotFoundError(
            f"Neither separate split CSVs ({splits_dir}/{{train,val,test}}.csv) "
            f"nor combined split file ({split_file}) exist."
        )
    return "combined_split_file", {name: split_file for name in EXPECTED_SPLITS}


def _validate_datasets(datasets: dict[str, ForgeryDataset]) -> None:
    """Verify split completeness, non-emptiness, uniqueness, and total size."""
    missing = [s for s in EXPECTED_SPLITS if s not in datasets]
    if missing:
        raise ValueError(f"Missing expected splits: {missing}")

    seen_across_splits: dict[str, str] = {}
    total_records = 0

    for split_name in EXPECTED_SPLITS:
        ds = datasets[split_name]
        n = len(ds)
        if n == 0:
            raise ValueError(f"Split '{split_name}' dataset is empty.")
        total_records += n

        seen_in_split: set[str] = set()
        for raw_path in ds.paths:
            norm = str(Path(str(raw_path).replace("\\", "/")).resolve()).lower()
            if norm in seen_in_split:
                raise ValueError(
                    f"Duplicate image path inside split '{split_name}': {raw_path}"
                )
            seen_in_split.add(norm)

            if norm in seen_across_splits:
                other = seen_across_splits[norm]
                raise ValueError(
                    f"Image path appears in multiple splits ('{other}' and '{split_name}'): "
                    f"{raw_path}"
                )
            seen_across_splits[norm] = split_name

    if total_records != EXPECTED_TOTAL_RECORDS:
        raise ValueError(
            f"Combined dataset size mismatch: expected {EXPECTED_TOTAL_RECORDS}, "
            f"got {total_records}"
        )


def build_loaders(config: dict[str, Any]) -> dict[str, DataLoader]:
    """Build reproducible train, val, and test DataLoaders from config."""
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    seed = int(config["seed"])
    pin_memory = torch.cuda.is_available()

    _, split_sources = _resolve_split_sources(config)

    datasets = {
        split_name: ForgeryDataset(
            split_csv_path=split_sources[split_name],
            config=config,
            split=split_name,
        )
        for split_name in EXPECTED_SPLITS
    }

    _validate_datasets(datasets)

    # Separate generator for deterministic Train DataLoader shuffling
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=train_generator,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }


if __name__ == "__main__":
    cfg = load_config("configs/data.yaml")
    source_mode, source_map = _resolve_split_sources(cfg)
    print(f"CSV source strategy: {source_mode}")
    for split_name in EXPECTED_SPLITS:
        print(f"  {split_name}: {source_map[split_name]}")

    loaders = build_loaders(cfg)
    img_size = int(cfg["image_size"])
    batch_size = int(cfg["batch_size"])
    print(f"\nbatch_size={batch_size}, num_workers={cfg['num_workers']}, "
          f"pin_memory={torch.cuda.is_available()}, seed={cfg['seed']}")

    for split_name in EXPECTED_SPLITS:
        loader = loaders[split_name]
        n_records = len(loader.dataset)
        n_batches = len(loader)
        remainder = n_records % batch_size
        dropped_batches = 1 if (loader.drop_last and remainder > 0) else 0
        dropped_records = remainder if dropped_batches else 0

        first_batch = None
        total_pos_px = 0
        total_mask_px = 0
        seen_samples = 0

        for batch in loader:
            imgs = batch["image"]
            masks = batch["mask"]
            labels = batch["label"]
            b = imgs.shape[0]

            assert imgs.shape == (b, 3, img_size, img_size), (
                f"{split_name}: bad image batch shape {tuple(imgs.shape)}"
            )
            assert masks.shape == (b, 1, img_size, img_size), (
                f"{split_name}: bad mask batch shape {tuple(masks.shape)}"
            )
            assert labels.shape == (b,), (
                f"{split_name}: bad label batch shape {tuple(labels.shape)}"
            )
            assert imgs.dtype == torch.float32, f"{split_name}: image dtype {imgs.dtype}"
            assert masks.dtype == torch.float32, f"{split_name}: mask dtype {masks.dtype}"
            assert labels.dtype == torch.int64, f"{split_name}: label dtype {labels.dtype}"

            uniq = set(torch.unique(masks).tolist())
            assert uniq.issubset({0.0, 1.0}), (
                f"{split_name}: non-binary mask values {sorted(uniq)}"
            )

            if first_batch is None:
                first_batch = {
                    "img_shape": list(imgs.shape),
                    "mask_shape": list(masks.shape),
                    "label_shape": list(labels.shape),
                    "img_dtype": imgs.dtype,
                    "mask_dtype": masks.dtype,
                    "label_dtype": labels.dtype,
                    "pos_frac": float(masks.mean().item()),
                    "labels": labels.tolist(),
                }

            total_pos_px += int(torch.count_nonzero(masks).item())
            total_mask_px += int(masks.numel())
            seen_samples += b

        agg_pos_frac = total_pos_px / total_mask_px if total_mask_px > 0 else 0.0
        print(f"\n=== {split_name.upper()} ===")
        print(f"  Records:                 {n_records}")
        print(f"  Batches:                 {n_batches}")
        print(f"  Dropped batches/records: {dropped_batches} batch / {dropped_records} records")
        print(f"  Samples iterated:        {seen_samples}")
        print(f"  First image batch shape: {first_batch['img_shape']} ({first_batch['img_dtype']})")
        print(f"  First mask batch shape:  {first_batch['mask_shape']} ({first_batch['mask_dtype']})")
        print(f"  First label batch shape: {first_batch['label_shape']} ({first_batch['label_dtype']})")
        print(f"  First batch labels:      {first_batch['labels']}")
        print(f"  First batch pos frac:    {first_batch['pos_frac']:.6f} ({100*first_batch['pos_frac']:.4f}%)")
        print(f"  Aggregate pos frac:      {agg_pos_frac:.6f} ({100*agg_pos_frac:.4f}%, {total_pos_px:,} / {total_mask_px:,} px)")

    print("\nAll DataLoader checks passed without errors.")
