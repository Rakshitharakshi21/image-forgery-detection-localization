"""Dataset audit script for Phase 1A, Step 2.

Reads the dataset path and random seed from configs/base.yaml, inspects every
image (and mask for tampered images) without modifying or copying any source
files, and writes:
  - data/manifest.csv
  - data/audit_report.txt
  - figures/audit/area_hist.png
  - figures/audit/quantiles.csv
  - figures/audit/overlay_random_40.png
  - figures/audit/overlay_smallest_40.png
  - figures/audit/overlay_largest_20.png
"""

import hashlib
import math
import random
import re
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # Save plots to disk without opening a GUI window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

# Regex matching CASIA image ID tokens like "ani00018" or "nat10150"
ID_TOKEN_PATTERN = re.compile(r"^[A-Za-z]+\d+$")

# Files that are known non-image OS metadata files to skip
SKIPPED_FILENAMES = {"Thumbs.db"}

# EXIF tag ID for image orientation
EXIF_ORIENTATION_TAG = 274


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hash of a file's raw bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_exif_orientation(pil_img: Image.Image):
    """Read EXIF orientation tag without rotating the image. Returns None if absent."""
    try:
        exif = pil_img.getexif()
        if not exif:
            return None
        val = exif.get(EXIF_ORIENTATION_TAG, None)
        return int(val) if val is not None else None
    except Exception:
        return None


def mask_to_grayscale(pil_img: Image.Image) -> np.ndarray:
    """Convert a mask image (L, RGB, RGBA, etc.) to a 2D uint8 grayscale array."""
    # For RGBA masks, convert("L") ignores the alpha channel and converts RGB.
    return np.array(pil_img.convert("L"), dtype=np.uint8)


def binarize_mask(gray_mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """Binarize a grayscale mask so values strictly greater than threshold become 1."""
    return (gray_mask > threshold).astype(np.uint8)


def compute_area_stats(
    binary_mask: np.ndarray,
    image_width: int,
    image_height: int,
) -> dict:
    """Compute forgery area, connected components, and bounding-box area ratio.

    - area_ratio uses the ORIGINAL image resolution (image_width * image_height).
    - bbox_area_ratio uses the mask resolution (mask_width * mask_height).
    """
    mask_height, mask_width = binary_mask.shape[:2]
    forged_pixels = int(np.count_nonzero(binary_mask))
    image_area = image_width * image_height
    area_ratio = float(forged_pixels / image_area) if image_area > 0 else 0.0

    if forged_pixels == 0:
        return {
            "forged_pixels": 0,
            "area_ratio": 0.0,
            "num_components": 0,
            "bbox_area_ratio": 0.0,
        }

    # Count 4-connected forged blobs (default structure in scipy.ndimage.label)
    _, num_components = ndimage.label(binary_mask)

    # Bounding box tightly enclosing all forged pixels
    ys, xs = np.nonzero(binary_mask)
    bbox_height = int(ys.max() - ys.min() + 1)
    bbox_width = int(xs.max() - xs.min() + 1)
    mask_area = mask_width * mask_height
    bbox_area_ratio = float((bbox_height * bbox_width) / mask_area) if mask_area > 0 else 0.0

    return {
        "forged_pixels": forged_pixels,
        "area_ratio": area_ratio,
        "num_components": int(num_components),
        "bbox_area_ratio": bbox_area_ratio,
    }


def parse_filename_tokens(stem: str, label: int) -> tuple[list[str], str, str]:
    """Split a filename stem by '_' without interpreting flag tokens.

    For tampered (label=1) files, extract bg_id and fg_id as the first and second
    tokens matching <letters><digits> (after leading flag tokens).
    """
    tokens = stem.split("_")
    bg_id = ""
    fg_id = ""
    if label == 1:
        # Skip tok0 ("Tp") and pick tokens matching <letters><digits>
        id_tokens = [tok for tok in tokens[1:] if ID_TOKEN_PATTERN.match(tok)]
        if len(id_tokens) >= 1:
            bg_id = id_tokens[0]
        if len(id_tokens) >= 2:
            fg_id = id_tokens[1]
    return tokens, bg_id, fg_id


def assign_duplicate_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Assign dup_group_id and dup_group_size per class.

    - Authentic (label=0): grouped by image SHA-256 hash.
    - Tampered  (label=1): grouped by mask SHA-256 hash.
    """
    dup_ids = [""] * len(df)
    dup_sizes = [0] * len(df)

    # Authentic grouping by image sha256
    au_mask = df["label"] == 0
    au_hashes = df.loc[au_mask, "sha256"].tolist()
    au_counts = Counter(au_hashes)
    au_map = {}
    next_id = 1
    for idx in df.index[au_mask]:
        h = df.at[idx, "sha256"]
        if not h:
            dup_ids[idx] = f"au_err_{next_id:04d}"
            dup_sizes[idx] = 1
            next_id += 1
            continue
        if h not in au_map:
            au_map[h] = f"au_{next_id:04d}"
            next_id += 1
        dup_ids[idx] = au_map[h]
        dup_sizes[idx] = au_counts[h]

    # Tampered grouping by mask_sha256
    tp_mask = df["label"] == 1
    tp_hashes = df.loc[tp_mask, "mask_sha256"].tolist()
    tp_counts = Counter(tp_hashes)
    tp_map = {}
    next_id = 1
    for idx in df.index[tp_mask]:
        h = df.at[idx, "mask_sha256"]
        if not h:
            dup_ids[idx] = f"tp_err_{next_id:04d}"
            dup_sizes[idx] = 1
            next_id += 1
            continue
        if h not in tp_map:
            tp_map[h] = f"tp_{next_id:04d}"
            next_id += 1
        dup_ids[idx] = tp_map[h]
        dup_sizes[idx] = tp_counts[h]

    df["dup_group_id"] = dup_ids
    df["dup_group_size"] = dup_sizes
    return df


def format_flags(flags: list[str]) -> str:
    """Join flag names with ';', or return 'none' if there are no flags."""
    return ";".join(flags) if flags else "none"


def make_overlay_image(image_path: Path, mask_path: Path, max_side: int = 320) -> np.ndarray:
    """Load an image/mask pair and draw the red mask boundary for visual review."""
    with Image.open(image_path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as gm:
        gray = mask_to_grayscale(gm)

    # Resize ONLY the display copy so the saved grid stays fast and readable.
    # Masks are always resized with nearest-neighbour interpolation.
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    elif gray.shape[:2] != (h, w):
        gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_NEAREST)

    binary = binarize_mask(gray, threshold=127)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    overlay = rgb.copy()
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), thickness=2)
    return overlay


def save_overlay_grid(
    rows: pd.DataFrame,
    out_path: Path,
    title: str,
    ncols: int,
) -> None:
    """Save a grid of image+mask-boundary overlay thumbnails."""
    n = len(rows)
    if n == 0:
        return
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.4, nrows * 2.3))
    axes_flat = np.array(axes).reshape(-1)

    for ax in axes_flat:
        ax.axis("off")

    for i, (_, row) in enumerate(rows.iterrows()):
        ax = axes_flat[i]
        img_path = Path(row["path"])
        mask_path = Path(row["mask_path"])
        overlay = make_overlay_image(img_path, mask_path)
        ax.imshow(overlay)
        short_name = img_path.name
        if len(short_name) > 28:
            short_name = short_name[:12] + "..." + short_name[-13:]
        ax.set_title(f"{short_name}\narea={float(row['area_ratio']):.5f}", fontsize=6.5)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_quantiles_and_histogram(tp_df: pd.DataFrame, audit_fig_dir: Path) -> None:
    """Create area_hist.png (log-scale x axis) and quantiles.csv for tampered images."""
    areas = tp_df["area_ratio"].astype(float).dropna().to_numpy()
    nonzero_areas = areas[areas > 0]
    zero_count = int(np.sum(areas == 0))

    quantile_specs = [
        ("min", 0.0),
        ("p01", 0.01),
        ("p05", 0.05),
        ("p10", 0.10),
        ("p25", 0.25),
        ("p50", 0.50),
        ("p75", 0.75),
        ("p90", 0.90),
        ("p95", 0.95),
        ("max", 1.0),
    ]
    thresholds = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]

    records = []
    for name, q in quantile_specs:
        records.append({"metric": f"area_ratio_{name}", "value": float(np.quantile(areas, q))})
    for thr in thresholds:
        records.append(
            {
                "metric": f"count_below_{thr}",
                "value": int(np.sum(areas < thr)),
            }
        )
    pd.DataFrame(records).to_csv(audit_fig_dir / "quantiles.csv", index=False)

    # Histogram on log-scale x axis (only positive values can be placed on a log axis)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if len(nonzero_areas) > 0:
        min_val = nonzero_areas.min()
        max_val = nonzero_areas.max()
        bins = np.logspace(np.log10(min_val), np.log10(max_val), 50)
        ax.hist(nonzero_areas, bins=bins, color="#2b6cb0", edgecolor="white", linewidth=0.4)
        ax.set_xscale("log")
        for thr in [0.01, 0.05, 0.1]:
            ax.axvline(thr, color="#c53030", linestyle="--", linewidth=1.0, alpha=0.8)
            ax.text(thr, ax.get_ylim()[1] * 0.92, f" {thr}", color="#c53030", fontsize=8)
    ax.set_xlabel("Forged area ratio (forged_pixels / original image area, log scale)")
    ax.set_ylabel("Number of tampered images")
    subtitle = f" (zero-area masks excluded from log axis: {zero_count})" if zero_count else ""
    ax.set_title(f"Tampered Forged Area Ratio Distribution (n={len(areas)}){subtitle}")
    ax.grid(True, which="both", axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(audit_fig_dir / "area_hist.png", dpi=150)
    plt.close(fig)


def write_audit_report(
    manifest_path: Path,
    report_path: Path,
    skipped_files: list[str],
    rgba_varying_alpha_count: int,
) -> str:
    """Read manifest.csv back from disk and compute every report number from it."""
    df = pd.read_csv(manifest_path, keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["dup_group_size"] = df["dup_group_size"].astype(int)

    au_df = df[df["label"] == 0]
    tp_df = df[df["label"] == 1]

    # Count every individual flag (a row may carry multiple ';'-separated flags)
    flag_counts: Counter = Counter()
    for val in df["issue_flag"]:
        if val == "none" or val == "":
            flag_counts["none"] += 1
        else:
            for fl in val.split(";"):
                flag_counts[fl] += 1

    # Duplicate groups and extra duplicate files per class
    def dup_stats(sub_df: pd.DataFrame) -> tuple[int, int]:
        grp = sub_df.groupby("dup_group_id")["dup_group_size"].first()
        dup_groups = grp[grp > 1]
        num_groups = int(len(dup_groups))
        extra_files = int((dup_groups - 1).sum())
        return num_groups, extra_files

    au_dup_groups, au_dup_extra = dup_stats(au_df)
    tp_dup_groups, tp_dup_extra = dup_stats(tp_df)

    # Counts by extension and label
    ext_label_counts = (
        df.groupby(["label", "extension"]).size().reset_index(name="count")
    )

    # Mask mode counts (tampered only)
    mask_mode_counts = tp_df["mask_mode"].value_counts().to_dict()

    # EXIF orientation counts (non-empty)
    exif_present = df[df["exif_orientation"] != ""]["exif_orientation"].value_counts().to_dict()

    lines = [
        "CASIA DATASET AUDIT REPORT",
        "==========================",
        f"Source manifest: {manifest_path}",
        "",
        "ROW COUNTS",
        f"  Total rows:      {len(df)}",
        f"  Authentic (0):   {len(au_df)}",
        f"  Tampered  (1):   {len(tp_df)}",
        "",
        "COUNTS BY LABEL AND EXTENSION",
    ]
    for _, r in ext_label_counts.iterrows():
        lbl_name = "Authentic" if int(r["label"]) == 0 else "Tampered "
        lines.append(f"  label={int(r['label'])} ({lbl_name})  ext={r['extension']}: {int(r['count'])}")

    lines.append("")
    lines.append("FLAG COUNTS (rows may have multiple flags)")
    for flag_name, count in sorted(flag_counts.items()):
        lines.append(f"  {flag_name}: {count}")

    lines.append("")
    lines.append("DUPLICATE GROUPS")
    lines.append(
        f"  Authentic (by image SHA-256): {au_dup_groups} groups, {au_dup_extra} extra duplicate files"
    )
    lines.append(
        f"  Tampered  (by mask SHA-256):  {tp_dup_groups} groups, {tp_dup_extra} extra duplicate files"
    )

    lines.append("")
    lines.append("TAMPERED MASK CHANNEL MODES")
    for mode, count in sorted(mask_mode_counts.items()):
        lines.append(f"  {mode}: {count}")
    lines.append(f"  RGBA masks with non-255 alpha pixel values: {rgba_varying_alpha_count}")

    lines.append("")
    lines.append("EXIF ORIENTATION TAGS PRESENT (not applied)")
    if exif_present:
        for val, count in sorted(exif_present.items(), key=lambda x: str(x[0])):
            lines.append(f"  orientation={val}: {count}")
    else:
        lines.append("  (none found)")

    lines.append("")
    lines.append("FILES SKIPPED")
    if skipped_files:
        for s in skipped_files:
            lines.append(f"  {s}")
    else:
        lines.append("  (none)")

    report_text = "\n".join(lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / "configs" / "base.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    dataset_root = Path(cfg["paths"]["dataset_root"])
    data_dir = project_root / cfg["paths"]["data_dir"]
    figures_dir = project_root / cfg["paths"]["figures_dir"] / "audit"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    au_dir = dataset_root / "Au"
    tp_dir = dataset_root / "Tp"
    gt_dir = dataset_root / "Gt"

    skipped_files: list[str] = []
    rows: list[dict] = []
    max_tokens = 0
    rgba_varying_alpha_count = 0

    # Collect authentic image paths (skip Thumbs.db)
    au_paths = []
    for p in sorted(au_dir.iterdir(), key=lambda x: x.name):
        if not p.is_file():
            continue
        if p.name in SKIPPED_FILENAMES:
            skipped_files.append(str(p))
            continue
        au_paths.append(p)

    # Collect tampered image paths
    tp_paths = []
    for p in sorted(tp_dir.iterdir(), key=lambda x: x.name):
        if not p.is_file():
            continue
        if p.name in SKIPPED_FILENAMES:
            skipped_files.append(str(p))
            continue
        tp_paths.append(p)

    # 1. Inspect authentic images
    for img_path in tqdm(au_paths, desc="Auditing Au"):
        tokens, bg_id, fg_id = parse_filename_tokens(img_path.stem, label=0)
        max_tokens = max(max_tokens, len(tokens))
        flags: list[str] = []
        row = {
            "path": str(img_path),
            "mask_path": "",
            "label": 0,
            "width": "",
            "height": "",
            "extension": img_path.suffix.lower(),
            "file_size_bytes": img_path.stat().st_size,
            "sha256": "",
            "mask_sha256": "",
            "mask_mode": "",
            "mask_width": "",
            "mask_height": "",
            "mask_unique_gray_values": "",
            "forged_pixels": "",
            "area_ratio": "",
            "num_components": "",
            "bbox_area_ratio": "",
            "exif_orientation": "",
            "bg_id": bg_id,
            "fg_id": fg_id,
            "_tokens": tokens,
        }
        try:
            row["sha256"] = sha256_file(img_path)
            with Image.open(img_path) as im:
                row["width"] = im.width
                row["height"] = im.height
                orient = get_exif_orientation(im)
                if orient is not None:
                    row["exif_orientation"] = orient
                    if orient != 1:
                        flags.append("exif_rotated")
        except Exception as exc:
            flags.append(f"read_error:{type(exc).__name__}")
        row["issue_flag"] = format_flags(flags)
        rows.append(row)

    # 2. Inspect tampered images and matching masks
    for img_path in tqdm(tp_paths, desc="Auditing Tp+Gt"):
        mask_path = gt_dir / f"{img_path.stem}_gt.png"
        tokens, bg_id, fg_id = parse_filename_tokens(img_path.stem, label=1)
        max_tokens = max(max_tokens, len(tokens))
        flags = []
        row = {
            "path": str(img_path),
            "mask_path": str(mask_path),
            "label": 1,
            "width": "",
            "height": "",
            "extension": img_path.suffix.lower(),
            "file_size_bytes": img_path.stat().st_size,
            "sha256": "",
            "mask_sha256": "",
            "mask_mode": "",
            "mask_width": "",
            "mask_height": "",
            "mask_unique_gray_values": "",
            "forged_pixels": "",
            "area_ratio": "",
            "num_components": "",
            "bbox_area_ratio": "",
            "exif_orientation": "",
            "bg_id": bg_id,
            "fg_id": fg_id,
            "_tokens": tokens,
        }
        try:
            row["sha256"] = sha256_file(img_path)
            with Image.open(img_path) as im:
                img_w, img_h = im.width, im.height
                row["width"] = img_w
                row["height"] = img_h
                orient = get_exif_orientation(im)
                if orient is not None:
                    row["exif_orientation"] = orient
                    if orient != 1:
                        flags.append("exif_rotated")

            if not mask_path.exists():
                flags.append("missing_mask")
            else:
                row["mask_sha256"] = sha256_file(mask_path)
                with Image.open(mask_path) as gm:
                    row["mask_mode"] = gm.mode
                    row["mask_width"] = gm.width
                    row["mask_height"] = gm.height
                    if gm.mode == "RGBA":
                        alpha = np.array(gm.getchannel("A"))
                        if np.any(alpha != 255):
                            rgba_varying_alpha_count += 1
                    gray = mask_to_grayscale(gm)

                uniq_vals = np.unique(gray).tolist()
                row["mask_unique_gray_values"] = ",".join(str(v) for v in uniq_vals)
                if any(v not in (0, 255) for v in uniq_vals):
                    flags.append("non_binary_mask")

                if (row["mask_width"], row["mask_height"]) != (img_w, img_h):
                    flags.append("size_mismatch")

                binary = binarize_mask(gray, threshold=127)
                stats = compute_area_stats(binary, img_w, img_h)
                row["forged_pixels"] = stats["forged_pixels"]
                row["area_ratio"] = stats["area_ratio"]
                row["num_components"] = stats["num_components"]
                row["bbox_area_ratio"] = stats["bbox_area_ratio"]

                if stats["forged_pixels"] == 0:
                    flags.append("empty_mask")
                if stats["area_ratio"] > 0.9:
                    flags.append("full_mask")
        except Exception as exc:
            flags.append(f"read_error:{type(exc).__name__}")

        row["issue_flag"] = format_flags(flags)
        rows.append(row)

    # Expand raw tokens into tok0, tok1, ..., tok{max_tokens-1}
    for row in rows:
        toks = row.pop("_tokens")
        for i in range(max_tokens):
            row[f"tok{i}"] = toks[i] if i < len(toks) else ""

    # Put columns in a clean, readable order
    tok_cols = [f"tok{i}" for i in range(max_tokens)]
    col_order = (
        [
            "path",
            "mask_path",
            "label",
            "width",
            "height",
            "extension",
            "file_size_bytes",
            "sha256",
            "mask_sha256",
            "mask_mode",
            "mask_width",
            "mask_height",
            "mask_unique_gray_values",
            "forged_pixels",
            "area_ratio",
            "num_components",
            "bbox_area_ratio",
            "exif_orientation",
        ]
        + tok_cols
        + ["bg_id", "fg_id", "dup_group_id", "dup_group_size", "issue_flag"]
    )

    df = pd.DataFrame(rows)
    df = assign_duplicate_groups(df)
    df = df[col_order]

    manifest_path = data_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False)

    # Build report strictly from the saved manifest.csv
    report_path = data_dir / "audit_report.txt"
    report_text = write_audit_report(
        manifest_path=manifest_path,
        report_path=report_path,
        skipped_files=skipped_files,
        rgba_varying_alpha_count=rgba_varying_alpha_count,
    )

    # Filter tampered rows with valid numeric area_ratio for plots/tables
    tp_df = df[df["label"] == 1].copy()
    tp_df["area_ratio"] = pd.to_numeric(tp_df["area_ratio"], errors="coerce")
    tp_valid = tp_df.dropna(subset=["area_ratio"])

    write_quantiles_and_histogram(tp_valid, figures_dir)

    # Random 40 tampered pairs (fixed seed from configs/base.yaml)
    rng = random.Random(seed)
    all_indices = tp_valid.index.tolist()
    rand_indices = rng.sample(all_indices, min(40, len(all_indices)))
    save_overlay_grid(
        tp_valid.loc[rand_indices],
        figures_dir / "overlay_random_40.png",
        title=f"Random 40 Tampered Image/Mask Pairs (seed={seed})",
        ncols=8,
    )

    # Smallest 40 NON-ZERO area_ratio tampered pairs
    tp_nonzero = tp_valid[tp_valid["area_ratio"] > 0]
    smallest_40 = tp_nonzero.sort_values("area_ratio", ascending=True).head(40)
    save_overlay_grid(
        smallest_40,
        figures_dir / "overlay_smallest_40.png",
        title="40 Smallest Non-Zero Forged Area Ratio Pairs",
        ncols=8,
    )

    # Largest 20 area_ratio tampered pairs
    largest_20 = tp_valid.sort_values("area_ratio", ascending=False).head(20)
    save_overlay_grid(
        largest_20,
        figures_dir / "overlay_largest_20.png",
        title="20 Largest Forged Area Ratio Pairs",
        ncols=5,
    )

    print(report_text)
    print(f"Saved manifest:  {manifest_path}")
    print(f"Saved report:    {report_path}")
    print(f"Saved audit dir: {figures_dir}")


if __name__ == "__main__":
    main()
