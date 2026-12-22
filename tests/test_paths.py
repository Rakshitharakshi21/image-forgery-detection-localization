"""Tests for configs/data.yaml and src/data/paths.py using verified dataset paths."""

from pathlib import Path

import pytest

from src.data.paths import load_config, mask_path_for, resolve

# Real verified examples taken directly from data/audits/pairing_audit.csv
VERIFIED_TP_PAIRS = [
    (
        r"C:\datasets\casia\Tp\Tp_D_CND_M_N_ani00018_sec00096_00138.tif",
        r"C:\datasets\casia\Gt\Tp_D_CND_M_N_ani00018_sec00096_00138_gt.png",
    ),
    (
        r"C:\datasets\casia\Tp\Tp_D_CND_M_N_art00076_art00077_10289.tif",
        r"C:\datasets\casia\Gt\Tp_D_CND_M_N_art00076_art00077_10289_gt.png",
    ),
    (
        r"C:\datasets\casia\Tp\Tp_D_CND_S_N_txt00028_txt00006_10848.jpg",
        r"C:\datasets\casia\Gt\Tp_D_CND_S_N_txt00028_txt00006_10848_gt.png",
    ),
]

# Real verified authentic image taken directly from data/splits/split_with_sizes.csv
VERIFIED_AU_IMAGE = r"C:\datasets\casia\Au\Au_ani_00001.jpg"


def test_load_config_values() -> None:
    cfg = load_config("configs/data.yaml")
    assert cfg["root"] == "C:/datasets/casia"
    assert cfg["splits_dir"] == "data/splits"
    assert cfg["split_file"] == "data/splits/split_with_sizes.csv"
    assert cfg["image_size"] == 256
    assert cfg["batch_size"] == 8
    assert cfg["num_workers"] == 2
    assert cfg["seed"] == 42
    assert cfg["imagenet_mean"] == [0.485, 0.456, 0.406]
    assert cfg["imagenet_std"] == [0.229, 0.224, 0.225]
    assert cfg["bins"] == {"small": 0.01, "medium": 0.10}


def test_resolve_relative_and_absolute_paths() -> None:
    rel_path = r"Tp\Tp_D_CND_M_N_ani00018_sec00096_00138.tif"
    abs_path = VERIFIED_TP_PAIRS[0][0]

    resolved_rel = resolve(rel_path)
    resolved_abs = resolve(abs_path)

    assert resolved_rel == resolved_abs
    assert resolved_rel.is_absolute()
    assert resolved_rel.exists()


def test_tampered_image_resolves_to_existing_mask() -> None:
    for tp_str, expected_gt_str in VERIFIED_TP_PAIRS:
        tp_resolved = resolve(tp_str)
        gt_resolved = mask_path_for(tp_str)
        expected_gt = Path(expected_gt_str).resolve()

        assert gt_resolved is not None
        assert gt_resolved == expected_gt
        assert tp_resolved.exists()
        assert gt_resolved.exists()


def test_authentic_image_returns_none_mask_path() -> None:
    assert mask_path_for(VERIFIED_AU_IMAGE) is None


def test_nonexistent_image_raises_file_not_found() -> None:
    missing = r"Tp\does_not_exist_00000.tif"
    with pytest.raises(FileNotFoundError):
        resolve(missing)


if __name__ == "__main__":
    print("Three verified tampered image/mask pairs:")
    for idx, (tp_str, _) in enumerate(VERIFIED_TP_PAIRS, start=1):
        img_p = resolve(tp_str)
        msk_p = mask_path_for(tp_str)
        print(f"  {idx}. image: {img_p} (exists={img_p.exists()})")
        print(f"     mask:  {msk_p} (exists={msk_p.exists()})")
