"""Configuration loading and safe dataset path resolution helpers.

Never modifies any image or mask and never applies EXIF rotation.
"""

from pathlib import Path
from typing import Any

import yaml

# Project root inferred from src/data/paths.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

REQUIRED_KEYS = (
    "root",
    "splits_dir",
    "split_file",
    "image_size",
    "batch_size",
    "num_workers",
    "seed",
    "imagenet_mean",
    "imagenet_std",
    "bins",
)
REQUIRED_BIN_KEYS = ("small", "medium")


def _is_int(value: Any) -> bool:
    """Return True if value is an int (excluding bool, which subclasses int in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def load_config(path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Load data YAML config, check required keys, and validate core settings."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_path

    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config file must define a YAML mapping: {cfg_path}")

    missing = [key for key in REQUIRED_KEYS if key not in cfg or cfg[key] is None]
    if missing:
        raise KeyError(f"Missing required config keys in {cfg_path}: {missing}")

    if not isinstance(cfg["bins"], dict):
        raise ValueError("Config key 'bins' must be a mapping containing 'small' and 'medium'.")
    missing_bins = [k for k in REQUIRED_BIN_KEYS if k not in cfg["bins"] or cfg["bins"][k] is None]
    if missing_bins:
        raise KeyError(f"Missing required keys under 'bins' in {cfg_path}: {missing_bins}")

    # Validate image_size, batch_size, and seed
    image_size = cfg["image_size"]
    if not _is_int(image_size) or image_size <= 0:
        raise ValueError(f"image_size must be a positive integer, got {image_size!r}")

    batch_size = cfg["batch_size"]
    if not _is_int(batch_size) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    seed = cfg["seed"]
    if not _is_int(seed) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    return cfg


def _get_config_root(config: dict[str, Any] | None = None) -> Path:
    cfg = config if config is not None else load_config()
    return Path(str(cfg["root"]).replace("\\", "/")).resolve()


def resolve(path: str | Path, config: dict[str, Any] | None = None) -> Path:
    """Resolve a CSV image path into an absolute path strictly under the dataset root.

    Handles both relative and already-absolute paths without joining the root twice,
    and normalizes Windows backslash separators.
    """
    root = _get_config_root(config)
    normalized = str(path).replace("\\", "/")
    candidate = Path(normalized)

    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()

    # Block any path escaping the configured dataset root
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Resolved path {resolved} is outside the configured dataset root {root}"
        ) from exc

    if not resolved.exists():
        raise FileNotFoundError(f"File does not exist: {resolved}")

    return resolved


def mask_path_for(image_path: str | Path, config: dict[str, Any] | None = None) -> Path | None:
    """Return the matching ground-truth mask path for an image, or None for authentic images.

    - Images under Au/ return None (authentic images have no physical mask file).
    - Images under Tp/ look inside Gt/ using the verified CASIA naming rule:
      1) <stem>_gt.png
      2) <stem>_gt<original_ext>
    """
    cfg = config if config is not None else load_config()
    root = _get_config_root(cfg)
    img_resolved = resolve(image_path, cfg)

    parent_name = img_resolved.parent.name.lower()
    if parent_name == "au":
        return None

    if parent_name == "tp":
        gt_dir = root / "Gt"
        # CASIA v2 masks verified in data/audits/pairing_audit.csv use the '_gt' suffix.
        png_candidate = gt_dir / f"{img_resolved.stem}_gt.png"
        orig_ext_candidate = gt_dir / f"{img_resolved.stem}_gt{img_resolved.suffix}"

        for cand in (png_candidate, orig_ext_candidate):
            if cand.exists():
                return cand.resolve()

        raise FileNotFoundError(
            f"No ground-truth mask found for {img_resolved}. Attempted:\n"
            f"  1) {png_candidate}\n"
            f"  2) {orig_ext_candidate}"
        )

    raise ValueError(
        f"Expected image under 'Au/' or 'Tp/', got parent folder '{img_resolved.parent.name}' "
        f"for path {img_resolved}"
    )
