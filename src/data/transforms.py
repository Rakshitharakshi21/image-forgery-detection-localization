"""Images use bilinear resizing. Masks use nearest-neighbour resizing and binary thresholding. Masks must never be rotated or flipped independently."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from src.data.paths import load_config, mask_path_for, resolve


def _validate_rgb_stats(values: Any, name: str, positive_only: bool = False) -> list[float]:
    """Validate a 3-element sequence of floats for RGB normalization."""
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError(f"{name} must be a list or tuple of 3 numbers, got {values!r}")
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} entries must be numeric, got {v!r}")
        fv = float(v)
        if positive_only and fv <= 0.0:
            raise ValueError(f"{name} entries must be > 0, got {fv!r}")
        out.append(fv)
    return out


class TransformPair:
    """Convert a PIL image and optional PIL mask into aligned PyTorch tensors.

    Never applies EXIF rotation, never adds data augmentation, and never applies
    image normalization or smooth interpolation to masks.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        if not isinstance(config, dict):
            raise ValueError("config must be a dictionary loaded from configs/data.yaml")

        for key in ("image_size", "imagenet_mean", "imagenet_std"):
            if key not in config or config[key] is None:
                raise KeyError(f"Missing required config key for TransformPair: '{key}'")

        image_size = config["image_size"]
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size <= 0:
            raise ValueError(f"image_size must be a positive integer, got {image_size!r}")

        self.image_size = image_size
        self.mean = _validate_rgb_stats(config["imagenet_mean"], "imagenet_mean")
        self.std = _validate_rgb_stats(
            config["imagenet_std"], "imagenet_std", positive_only=True
        )

        # ToTensor maps uint8 [0, 255] -> float32 [0.0, 1.0], then Normalize applies ImageNet stats.
        self._image_to_tensor = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=self.mean, std=self.std),
            ]
        )

    def __call__(
        self,
        image_pil: Image.Image,
        mask_pil_or_none: Image.Image | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        size = (self.image_size, self.image_size)

        # Image processing: RGB -> bilinear resize -> ToTensor -> ImageNet Normalize
        image_rgb = image_pil.convert("RGB")
        image_resized = image_rgb.resize(size, Image.BILINEAR)
        image_tensor = self._image_to_tensor(image_resized).to(dtype=torch.float32)

        # Mask processing: all-zero tensor for authentic images, else L -> NEAREST -> > 127 -> float32
        if mask_pil_or_none is None:
            mask_tensor = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        else:
            mask_gray = mask_pil_or_none.convert("L")
            mask_resized = mask_gray.resize(size, Image.NEAREST)
            # Threshold directly on raw 0..255 uint8 array (NOT after ToTensor scaling).
            mask_arr = (np.array(mask_resized, dtype=np.uint8) > 127).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_arr).unsqueeze(0)

        # Explicit sanity assertions
        assert image_tensor.shape == (3, self.image_size, self.image_size), (
            f"Expected image shape (3, {self.image_size}, {self.image_size}), "
            f"got {tuple(image_tensor.shape)}"
        )
        assert mask_tensor.shape == (1, self.image_size, self.image_size), (
            f"Expected mask shape (1, {self.image_size}, {self.image_size}), "
            f"got {tuple(mask_tensor.shape)}"
        )
        assert image_tensor.shape[1:] == mask_tensor.shape[1:], (
            f"Spatial mismatch: image {tuple(image_tensor.shape[1:])} vs "
            f"mask {tuple(mask_tensor.shape[1:])}"
        )
        assert image_tensor.dtype == torch.float32, f"Expected float32 image, got {image_tensor.dtype}"
        assert mask_tensor.dtype == torch.float32, f"Expected float32 mask, got {mask_tensor.dtype}"

        unique_vals = set(torch.unique(mask_tensor).tolist())
        assert unique_vals.issubset({0.0, 1.0}), (
            f"Mask values must be a subset of {{0.0, 1.0}}, got {sorted(unique_vals)}"
        )

        return image_tensor, mask_tensor


if __name__ == "__main__":
    cfg = load_config("configs/data.yaml")
    split_df = pd.read_csv(cfg["split_file"], keep_default_na=False)
    split_df["label"] = split_df["label"].astype(int)
    split_df["area_ratio_num"] = pd.to_numeric(split_df["area_ratio"], errors="coerce")

    small_tp = split_df[(split_df["label"] == 1) & (split_df["area_ratio_num"] < 0.01)]
    sample_row = small_tp.iloc[0]

    img_path = resolve(sample_row["path"], cfg)
    msk_path = mask_path_for(img_path, cfg)
    assert msk_path is not None, f"Expected a mask for tampered image {img_path}"

    # Load both with PIL (never apply EXIF rotation)
    with Image.open(img_path) as im_raw, Image.open(msk_path) as gm_raw:
        orig_img_size = im_raw.size  # (width, height)
        orig_msk_size = gm_raw.size  # (width, height)
        orig_forged_px = int(np.count_nonzero(np.array(gm_raw.convert("L"), dtype=np.uint8) > 127))

        transform = TransformPair(cfg)
        image_tensor, mask_tensor = transform(im_raw, gm_raw)

    resized_forged_px = int(torch.count_nonzero(mask_tensor).item())
    unique_mask_vals = torch.unique(mask_tensor).tolist()

    print(f"Selected image filename:         {Path(img_path).name}")
    print(f"Selected mask filename:          {Path(msk_path).name}")
    print(f"Original image dimensions (WxH): {orig_img_size[0]}x{orig_img_size[1]}")
    print(f"Original mask dimensions (WxH):  {orig_msk_size[0]}x{orig_msk_size[1]}")
    print(f"Original forged-pixel count:     {orig_forged_px}")
    print(f"Image tensor shape:              {list(image_tensor.shape)}")
    print(f"Mask tensor shape:               {list(mask_tensor.shape)}")
    print(f"Image tensor dtype:              {image_tensor.dtype}")
    print(f"Mask tensor dtype:               {mask_tensor.dtype}")
    print(f"Unique mask values:              {unique_mask_vals}")
    print(f"Forged-pixel count after resize: {resized_forged_px}")
