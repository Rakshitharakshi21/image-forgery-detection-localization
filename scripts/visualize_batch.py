"""Visual verification of transformed image/mask alignment (Day 2 — Step 6).

Uses the existing ForgeryDataset (and its internal TransformPair) without
duplicating image/mask loading or preprocessing logic.

Creates:
  - figures/day2/samples_test.png      (10 rows x 3 cols: 4 small, 3 medium, 3 large)
  - figures/day2/samples_by_split.png  (3 rows x 3 cols: Train, Val, Test)
"""

import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# Allow importing from src/ when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ForgeryDataset
from src.data.paths import load_config

SEED = 42
SPLITS = ("train", "val", "test")
CATEGORIES = ("small", "medium", "large")


def unnormalize_image(
    img_tensor: torch.Tensor,
    mean: list[float],
    std: list[float],
) -> np.ndarray:
    """Reverse ImageNet normalization and return an RGB uint8 array [H, W, 3]."""
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    img = (img_tensor * std_t + mean_t).clamp(0.0, 1.0)
    arr = (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return arr


def mask_contour(binary_mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Compute a crisp binary contour (mask minus 1-pixel erosion, optionally dilated)."""
    b = binary_mask.astype(bool)
    if not np.any(b):
        return np.zeros_like(b, dtype=bool)
    padded = np.pad(b, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    edge = b & (~eroded)
    for _ in range(max(0, thickness - 1)):
        pe = np.pad(edge, 1, mode="constant", constant_values=False)
        edge = (
            pe[1:-1, 1:-1]
            | pe[:-2, 1:-1]
            | pe[2:, 1:-1]
            | pe[1:-1, :-2]
            | pe[1:-1, 2:]
        )
    return edge


def draw_red_contour(rgb_arr: np.ndarray, mask_arr: np.ndarray) -> np.ndarray:
    """Overlay a red contour boundary (not a filled mask) onto an RGB image."""
    assert rgb_arr.shape[:2] == mask_arr.shape[:2], (
        f"Spatial mismatch: image {rgb_arr.shape[:2]} vs mask {mask_arr.shape[:2]}"
    )
    overlay = rgb_arr.copy()
    edge = mask_contour(mask_arr > 0.5, thickness=2)
    overlay[edge] = [255, 0, 0]
    return overlay


def save_test_samples_figure(
    test_ds: ForgeryDataset,
    cfg: dict,
    out_path: Path,
) -> list[dict]:
    """Create figures/day2/samples_test.png (10 rows x 3 cols: 4 small, 3 medium, 3 large)."""
    rng = random.Random(SEED)
    quotas = [("small", 4), ("medium", 3), ("large", 3)]
    selected_indices: list[int] = []

    for cat, k in quotas:
        candidates = [
            i for i, (lbl, sb) in enumerate(zip(test_ds.labels, test_ds.size_bins))
            if lbl == 1 and sb == cat
        ]
        if len(candidates) < k:
            raise ValueError(
                f"Test split has only {len(candidates)} tampered '{cat}' samples; need {k}."
            )
        selected_indices.extend(rng.sample(candidates, k))

    mean = cfg["imagenet_mean"]
    std = cfg["imagenet_std"]
    selected_info: list[dict] = []

    fig, axes = plt.subplots(10, 3, figsize=(11.5, 31.0))
    col_titles = [
        "Transformed RGB Image",
        "Transformed Binary Mask",
        "RGB + Red Mask Boundary",
    ]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=11, fontweight="bold", pad=22)

    for r_idx, ds_idx in enumerate(selected_indices):
        sample = test_ds[ds_idx]
        img_t = sample["image"]
        mask_t = sample["mask"]
        assert img_t.shape[1:] == mask_t.shape[1:]

        rgb = unnormalize_image(img_t, mean, std)
        mask_2d = mask_t.squeeze(0).numpy()
        overlay = draw_red_contour(rgb, mask_2d)

        fname = Path(sample["path"]).name
        cat = sample["size_bin"]
        ar = sample["area_ratio"]
        forged_px = int(np.count_nonzero(mask_2d > 0.5))

        selected_info.append(
            {
                "filename": fname,
                "size_bin": cat,
                "area_ratio": ar,
                "forged_px_256": forged_px,
            }
        )

        axes[r_idx, 0].imshow(rgb)
        axes[r_idx, 1].imshow(mask_2d, cmap="gray", vmin=0.0, vmax=1.0)
        axes[r_idx, 2].imshow(overlay)

        row_label = (
            f"#{r_idx + 1}  {fname}  |  category={cat}  |  "
            f"area_ratio={ar:.6f}  |  forged_px@256={forged_px}"
        )
        # Put readable title above the middle column without colliding with row 0 headers
        if r_idx == 0:
            axes[0, 1].text(
                0.5, 1.02, row_label,
                transform=axes[0, 1].transAxes,
                ha="center", va="bottom",
                fontsize=8.2, fontweight="bold",
            )
        else:
            axes[r_idx, 1].set_title(
                row_label,
                fontsize=8.2,
                fontweight="bold",
                pad=6,
            )

        for c_idx in range(3):
            axes[r_idx, c_idx].axis("off")

    fig.suptitle(
        "Test Split Alignment Verification — 10 Deterministic Tampered Samples (seed=42)",
        fontsize=13,
        fontweight="bold",
        y=0.996,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.992])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return selected_info


def save_samples_by_split_figure(
    datasets: dict[str, ForgeryDataset],
    cfg: dict,
    out_path: Path,
) -> dict[str, list[dict]]:
    """Create figures/day2/samples_by_split.png (3 rows: Train/Val/Test x 3 cols)."""
    mean = cfg["imagenet_mean"]
    std = cfg["imagenet_std"]
    split_titles = {"train": "Train", "val": "Validation", "test": "Test"}
    chosen_log: dict[str, list[dict]] = {}

    fig, axes = plt.subplots(3, 3, figsize=(12.5, 11.5))

    for r_idx, split_name in enumerate(SPLITS):
        ds = datasets[split_name]
        tp_indices = [i for i, lbl in enumerate(ds.labels) if lbl == 1]
        rng = random.Random(SEED + 100 + r_idx)
        chosen = rng.sample(tp_indices, 3)
        chosen_log[split_name] = []

        for c_idx, ds_idx in enumerate(chosen):
            sample = ds[ds_idx]
            rgb = unnormalize_image(sample["image"], mean, std)
            mask_2d = sample["mask"].squeeze(0).numpy()
            overlay = draw_red_contour(rgb, mask_2d)

            fname = Path(sample["path"]).name
            cat = sample["size_bin"]
            ar = sample["area_ratio"]
            chosen_log[split_name].append(
                {"filename": fname, "size_bin": cat, "area_ratio": ar}
            )

            ax = axes[r_idx, c_idx]
            ax.imshow(overlay)
            ax.set_title(
                f"{split_titles[split_name]} | {cat} (area={ar:.4f})\n{fname}",
                fontsize=7.6,
                pad=6,
            )
            ax.axis("off")

    fig.suptitle(
        "Transformed RGB + Red Mask Boundary by Split (seed=42, 3 distinct tampered samples per split)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return chosen_log


def scan_all_tampered_masks(datasets: dict[str, ForgeryDataset]) -> dict[str, dict]:
    """Scan EVERY tampered sample in train, val, and test through ForgeryDataset."""
    summary: dict[str, dict] = {}
    for split_name in SPLITS:
        ds = datasets[split_name]
        au_count = sum(1 for lbl in ds.labels if lbl == 0)
        tp_indices = [i for i, lbl in enumerate(ds.labels) if lbl == 1]

        cat_counts = {c: 0 for c in CATEGORIES}
        empty_by_cat = {c: 0 for c in CATEGORIES}
        lt10_by_cat = {c: 0 for c in CATEGORIES}
        empty_files: list[str] = []
        lt10_files: list[tuple[str, str, int]] = []

        for idx in tp_indices:
            cat_counts[ds.size_bins[idx]] += 1

        subset = Subset(ds, tp_indices)
        loader = DataLoader(subset, batch_size=16, shuffle=False, drop_last=False, num_workers=0)

        for batch in loader:
            masks = batch["mask"]  # [B, 1, H, W]
            paths = batch["path"]
            bins = batch["size_bin"]
            for i in range(masks.shape[0]):
                forged_px = int(torch.count_nonzero(masks[i]).item())
                cat = str(bins[i])
                fname = Path(paths[i]).name
                if forged_px == 0:
                    empty_by_cat[cat] += 1
                    empty_files.append(fname)
                elif forged_px < 10:
                    lt10_by_cat[cat] += 1
                    lt10_files.append((fname, cat, forged_px))

        summary[split_name] = {
            "au_count": au_count,
            "tp_count": len(tp_indices),
            "cat_counts": cat_counts,
            "empty_total": sum(empty_by_cat.values()),
            "empty_by_cat": empty_by_cat,
            "empty_files": empty_files,
            "lt10_total": sum(lt10_by_cat.values()),
            "lt10_by_cat": lt10_by_cat,
            "lt10_files": lt10_files,
        }
    return summary


def main() -> None:
    cfg = load_config("configs/data.yaml")
    out_dir = PROJECT_ROOT / "figures" / "day2"
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        split_name: ForgeryDataset(cfg["split_file"], cfg, split=split_name)
        for split_name in SPLITS
    }

    # Task 2: samples_test.png (10 rows x 3 cols: 4 small, 3 medium, 3 large)
    test_fig_path = out_dir / "samples_test.png"
    selected_test = save_test_samples_figure(datasets["test"], cfg, test_fig_path)

    # Task 3: samples_by_split.png (3 rows x 3 cols)
    split_fig_path = out_dir / "samples_by_split.png"
    selected_by_split = save_samples_by_split_figure(datasets, cfg, split_fig_path)

    # Tasks 4 & 5: scan every tampered mask across Train, Validation, and Test
    stats = scan_all_tampered_masks(datasets)

    print("=== 10 SELECTED TEST SAMPLES (seed=42: 4 small, 3 medium, 3 large) ===")
    for i, item in enumerate(selected_test, start=1):
        print(
            f"  {i:2d}. {item['filename']} | category={item['size_bin']:6s} | "
            f"area_ratio={item['area_ratio']:.6f} | forged_px@256={item['forged_px_256']}"
        )

    print("\n=== SAMPLES BY SPLIT (seed=42) ===")
    for split_name in SPLITS:
        items = selected_by_split[split_name]
        print(f"  {split_name.upper()}:")
        for item in items:
            print(f"    - {item['filename']} | category={item['size_bin']} | area_ratio={item['area_ratio']:.6f}")

    print("\n=== FULL TAMPERED MASK SCAN & SPLIT STATISTICS (ALL 5,123 TAMPERED) ===")
    for split_name in SPLITS:
        st = stats[split_name]
        print(f"\n  [{split_name.upper()}]")
        print(f"    Total authentic images:          {st['au_count']}")
        print(f"    Total tampered images:           {st['tp_count']}")
        print(
            f"    Tampered categories (Tp only):   "
            f"small={st['cat_counts']['small']}, "
            f"medium={st['cat_counts']['medium']}, "
            f"large={st['cat_counts']['large']}"
        )
        print(
            f"    Empty masks after resize:        {st['empty_total']} "
            f"(small={st['empty_by_cat']['small']}, "
            f"medium={st['empty_by_cat']['medium']}, "
            f"large={st['empty_by_cat']['large']})"
        )
        if st["empty_files"]:
            print(f"      Empty files: {st['empty_files']}")
        print(
            f"    Non-empty < 10 forged px:        {st['lt10_total']} "
            f"(small={st['lt10_by_cat']['small']}, "
            f"medium={st['lt10_by_cat']['medium']}, "
            f"large={st['lt10_by_cat']['large']})"
        )
        if st["lt10_files"]:
            print(f"      <10px files: {st['lt10_files']}")

    print("\n=== GENERATED FIGURES ===")
    for p in (test_fig_path, split_fig_path):
        print(f"  {p} ({p.stat().st_size:,} bytes, exists={p.exists()})")


if __name__ == "__main__":
    main()
