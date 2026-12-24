"""PyTorch Dataset for joint image forgery detection and localization.

Loads images and masks with PIL only, never applies EXIF rotation, creates
all-zero masks in memory for authentic images, and applies no augmentation.
"""

from collections import Counter
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.paths import load_config, mask_path_for, resolve
from src.data.transforms import TransformPair

REQUIRED_COLUMNS = ("path", "label", "area_ratio")
VALID_SPLITS = ("train", "val", "test")


def _derive_size_bin(area_ratio: float, small_thr: float, medium_thr: float) -> str:
    """Derive lowercase size_bin ('small', 'medium', or 'large') from area_ratio."""
    if area_ratio < small_thr:
        return "small"
    if area_ratio < medium_thr:
        return "medium"
    return "large"


class ForgeryDataset(Dataset):
    """Dataset returning aligned image/mask tensors and sample metadata."""

    def __init__(
        self,
        split_csv_path: str | Path,
        config: dict[str, Any],
        split: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.split = split.lower() if split is not None else None
        if self.split is not None and self.split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split name {split!r}. Expected one of {VALID_SPLITS} or None."
            )

        csv_path = Path(split_csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {csv_path}")

        df = pd.read_csv(csv_path, keep_default_na=False)

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise KeyError(
                f"Missing required columns in {csv_path}: {missing_cols}"
            )

        # Filter by split column when a split name is provided and column exists.
        # If a standalone CSV has no 'split' column, keep all rows.
        if self.split is not None and "split" in df.columns:
            split_vals = df["split"].astype(str).str.strip().str.lower()
            df = df[split_vals == self.split].copy()
        else:
            df = df.copy()

        df = df.reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(
                f"No rows found in {csv_path} for split={self.split!r}."
            )

        # Read bin thresholds directly from configuration
        small_thr = float(config["bins"]["small"])
        medium_thr = float(config["bins"]["medium"])

        # Validate labels and area_ratio, and derive size_bin
        labels: list[int] = []
        area_ratios: list[float] = []
        size_bins: list[str] = []

        for row_idx, row in df.iterrows():
            raw_path = str(row["path"]).strip()
            if not raw_path:
                raise ValueError(f"Empty path at row {row_idx} in {csv_path}")

            raw_label = str(row["label"]).strip()
            if raw_label not in ("0", "1"):
                raise ValueError(
                    f"Invalid label {row['label']!r} at row {row_idx} in {csv_path}. "
                    "Expected 0 (authentic) or 1 (tampered)."
                )
            lbl = int(raw_label)
            labels.append(lbl)

            raw_ar = str(row["area_ratio"]).strip()
            if lbl == 0:
                if raw_ar == "":
                    ar = 0.0
                else:
                    ar = float(raw_ar)
            else:
                if raw_ar == "":
                    raise ValueError(
                        f"Missing area_ratio for tampered row {row_idx} ({raw_path})."
                    )
                ar = float(raw_ar)

            if not math.isfinite(ar) or ar < 0.0 or ar > 1.0:
                raise ValueError(
                    f"Invalid area_ratio {ar!r} at row {row_idx} ({raw_path}). "
                    "Expected a finite value in [0.0, 1.0]."
                )

            area_ratios.append(ar)
            if lbl == 0:
                # Authentic rows have no forged region; keep them out of small/medium/large.
                size_bins.append("na")
            else:
                size_bins.append(_derive_size_bin(ar, small_thr, medium_thr))

        df["label"] = labels
        df["area_ratio"] = area_ratios
        df["size_bin"] = size_bins

        self.df = df
        self.paths: list[str] = df["path"].astype(str).tolist()
        self.labels: list[int] = labels
        self.area_ratios: list[float] = area_ratios
        self.size_bins: list[str] = size_bins

        # Preserve optional metadata columns without altering split assignments
        self.area_bin: list[str] = (
            df["area_bin"].astype(str).tolist() if "area_bin" in df.columns else []
        )
        self.size_category: list[str] = (
            df["size_category"].astype(str).tolist()
            if "size_category" in df.columns
            else []
        )
        self.group_id: list[str] = (
            df["group_id"].astype(str).tolist() if "group_id" in df.columns else []
        )

        self.transform = TransformPair(config)

        # Print authoritative per-bin counts once at dataset load time
        bin_counts = Counter(self.size_bins)
        split_tag = self.split if self.split is not None else "all"
        print(
            f"[ForgeryDataset split={split_tag}] size_bin counts: "
            f"na={bin_counts['na']}, small={bin_counts['small']}, "
            f"medium={bin_counts['medium']}, large={bin_counts['large']}"
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        raw_path = self.paths[idx]
        lbl = self.labels[idx]
        area_ratio = self.area_ratios[idx]
        size_bin = self.size_bins[idx]

        img_path = resolve(raw_path, self.config)

        # Open image with PIL in RGB; never apply EXIF rotation
        with Image.open(img_path) as im:
            img_rgb = im.convert("RGB")
            orig_img_size = img_rgb.size  # (width, height)

        if lbl == 1:
            msk_path = mask_path_for(img_path, self.config)
            if msk_path is None:
                raise RuntimeError(
                    f"Expected a ground-truth mask for tampered image {img_path}, got None."
                )
            with Image.open(msk_path) as gm:
                mask_gray = gm.convert("L")
                orig_msk_size = mask_gray.size  # (width, height)

            # Verify dimensions match BEFORE any resizing
            if orig_img_size != orig_msk_size:
                raise RuntimeError(
                    f"Image/mask dimension mismatch before resizing: "
                    f"image={img_path} ({orig_img_size[0]}x{orig_img_size[1]}) vs "
                    f"mask={msk_path} ({orig_msk_size[0]}x{orig_msk_size[1]})"
                )

            image_tensor, mask_tensor = self.transform(img_rgb, mask_gray)
        else:
            # Authentic image: do not load a physical mask file
            image_tensor, mask_tensor = self.transform(img_rgb, None)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(lbl, dtype=torch.int64),
            "path": str(img_path),
            "area_ratio": float(area_ratio),
            "size_bin": size_bin,
        }


def _print_sample(title: str, sample: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(f"Filename: {Path(sample['path']).name}")
    print(f"Label:    {sample['label'].item()}")
    for key, val in sample.items():
        if isinstance(val, torch.Tensor):
            extra = f", value={val.item()}" if val.ndim == 0 else ""
            print(
                f"  {key:11s} | type={type(val).__name__} | "
                f"shape={list(val.shape)} | dtype={val.dtype}{extra}"
            )
        else:
            print(f"  {key:11s} | type={type(val).__name__} | value={val!r}")


if __name__ == "__main__":
    cfg = load_config("configs/data.yaml")
    dataset = ForgeryDataset(cfg["split_file"], cfg, split="train")

    print(f"Train Dataset length: {len(dataset)}")

    # 1. Index 0
    sample_zero = dataset[0]
    _print_sample("Sample 0 (index=0)", sample_zero)

    # 2. Deterministic random tampered training sample (seed=42)
    tp_indices = [i for i, lbl in enumerate(dataset.labels) if lbl == 1]
    rng = random.Random(42)
    rand_idx = rng.choice(tp_indices)
    sample_tp = dataset[rand_idx]
    _print_sample(f"Random Tampered Sample (seed=42, index={rand_idx})", sample_tp)

    print("\nBoth samples loaded without errors.")
